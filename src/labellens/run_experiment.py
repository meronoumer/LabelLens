"""The avatar_v1 experiment runner: runs benchmark_v2 against both the
baseline Actor (frozen SYSTEM_INSTRUCTIONS) and the optimized Actor
(SYSTEM_INSTRUCTIONS + accepted Comparator guidance), 3 independent
repetitions each, in fully separated output directories.

    python -m labellens.run_experiment --repetitions 3 --arm both
    python -m labellens.run_experiment --resume   # after a rate-limit interruption

Reuses run_baseline.py's `run_benchmark`/`write_outputs` completely
unmodified -- this file only supplies the repetition loop, the
baseline-vs-optimized LLMClient factories, and (new) resume logic. The
two arms differ *only* in which `instructions` string is passed to
OpenAILLMClient; model, tools, orchestrator, benchmark, and scorer are
identical for both, with or without --resume.

Resume is purely an infrastructure mechanism: each case is still executed
as one completely normal, independent `run_benchmark([case], ...)` call --
identical to a from-scratch run of that case -- never a continuation of a
partial trajectory. "Already complete" means an (arm, repetition, case_id)
has a saved result row with infrastructure_error=False; anything missing
or previously flagged as an infrastructure error is (re)run.

Makes real, billed OpenAI API calls -- 3 reps x 8 cases per arm. Never
run by the automated test suite (which injects MockLLMClient; see
tests/test_run_experiment.py) and never run automatically by any other
script in this codebase.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Optional

from labellens.agent.llm_client import LLMClient, OpenAILLMClient
from labellens.parameter_set_scoring import score_parameter_set
from labellens.run_baseline import DEFAULT_SNAPSHOT_ROOT, load_benchmark_cases, run_benchmark, write_outputs

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "experiments" / "avatar_v1"
DEFAULT_BENCHMARK = "benchmark_v2"
DEFAULT_EVIDENCE_BACKEND = "benchmark_v1"  # benchmark_v2 has no evidence of its own -- see its manifest.json
DEFAULT_REPETITIONS = 3


class RateLimitStop(Exception):
    """Raised internally the moment a RateLimitError is detected, to stop
    the whole invocation immediately rather than continuing through the
    remaining cases/reps/arms. Caught in `main()`. Never triggers an
    automatic retry -- the user re-invokes the command with --resume once
    the rate-limit window has reset.
    """


def baseline_llm_client_factory() -> LLMClient:
    """No instructions override -- the frozen SYSTEM_INSTRUCTIONS, unchanged."""
    return OpenAILLMClient()


def optimized_llm_client_factory_for(instructions: str) -> Callable[[], LLMClient]:
    """Returns a zero-arg factory building an Actor that differs from the
    baseline *only* in which instructions string it's given."""

    def factory() -> LLMClient:
        return OpenAILLMClient(instructions=instructions)

    return factory


# -- resume bookkeeping -------------------------------------------------------


def _is_rate_limit_error(result: dict) -> bool:
    message = result.get("infrastructure_error_message") or ""
    return bool(result.get("infrastructure_error")) and message.startswith("RateLimitError")


def load_existing_results(rep_dir: Path) -> dict[str, dict]:
    """Load a rep's already-written results.jsonl, keyed by case_id.

    Empty dict if the rep has never been run (no results.jsonl yet) --
    not an error, just "nothing done here so far."
    """
    results_path = rep_dir / "results.jsonl"
    if not results_path.exists():
        return {}
    with results_path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return {row["case_id"]: row for row in rows}


def cases_needing_run(cases: list[dict], existing_by_id: dict[str, dict]) -> list[dict]:
    """A case needs (re)running if it has no existing result at all, or its
    only existing result is an infrastructure failure -- which was never a
    valid completed experimental execution in the first place.
    """
    return [
        case
        for case in cases
        if case["case_id"] not in existing_by_id or existing_by_id[case["case_id"]].get("infrastructure_error")
    ]


def existing_rep_dirs_with_results(output_root: Path, arm_names: list[str], repetitions: int) -> list[Path]:
    """Every rep directory, across the given arms, that already has a
    results.jsonl -- used to decide whether --resume is required."""
    found = []
    for arm_name in arm_names:
        for rep in range(1, repetitions + 1):
            rep_dir = output_root / arm_name / f"rep_{rep}"
            if (rep_dir / "results.jsonl").exists():
                found.append(rep_dir)
    return found


def _with_parameter_set_correct(case: dict, result: dict, rep_dir: Path) -> dict:
    """Merge the Experiment-3-only parameter_set_correct metric into a
    score_case() result, without altering any of its existing fields.

    Reads the trajectory run_benchmark already saved for this case (if
    the run succeeded) -- never re-executes or re-scores anything. Cases
    that declare neither required_parameters nor forbidden_parameters
    (every benchmark_v1/v2 case, and benchmark_v3's parameter-free
    controls) simply get parameter_set_correct=None, the same
    not_applicable convention score_case already uses elsewhere.
    """
    infrastructure_error = result.get("infrastructure_error_message")
    trajectory: dict = {}
    if infrastructure_error is None:
        traj_path = rep_dir / "trajectories" / f"{case['case_id']}.json"
        if traj_path.exists():
            trajectory = json.loads(traj_path.read_text(encoding="utf-8"))
    return {**result, **score_parameter_set(case, trajectory, infrastructure_error=infrastructure_error)}


# -- running one arm ----------------------------------------------------------


def run_arm(
    arm_name: str,
    cases: list[dict],
    output_root: Path,
    repetitions: int,
    llm_client_factory: Callable[[], LLMClient],
    backend: str = DEFAULT_EVIDENCE_BACKEND,
    resume: bool = False,
) -> list[Path]:
    """Run `repetitions` independent passes over `cases` for one arm
    (baseline or optimized), each in its own rep_N/ subdirectory.

    With resume=True: a case already represented by a valid
    (infrastructure_error=False) result in a rep's results.jsonl is
    skipped entirely -- no API call, its result row and trajectory file
    are never touched. A case missing entirely, or whose only existing
    result is an infrastructure error, is (re)run as a completely normal,
    independent execution.

    With resume=False (the default): every case in every rep is run from
    scratch, exactly as before resume support existed.

    Cases are executed one at a time via repeated single-case calls to
    the unmodified `run_benchmark`, rather than one call with the whole
    list, specifically so a RateLimitError can stop this function
    immediately (raising RateLimitStop) instead of letting
    run_benchmark's own per-case catch-and-continue loop burn through
    every remaining case first.
    """
    rep_dirs = []
    for rep in range(1, repetitions + 1):
        rep_dir = output_root / arm_name / f"rep_{rep}"
        existing_by_id = load_existing_results(rep_dir) if resume else {}
        to_run = cases_needing_run(cases, existing_by_id)

        if not to_run:
            print(f"=== {arm_name} / rep_{rep}: already complete ({len(cases)} case(s)), skipping ===")
            rep_dirs.append(rep_dir)
            continue

        already_done = len(cases) - len(to_run)
        print(f"=== {arm_name} / rep_{rep}: {len(to_run)} case(s) to run, {already_done} already complete ===")

        results_by_id = dict(existing_by_id)
        rate_limited = False
        for case in to_run:
            [result] = run_benchmark([case], rep_dir, backend=backend, llm_client_factory=llm_client_factory)
            result = _with_parameter_set_correct(case, result, rep_dir)
            results_by_id[case["case_id"]] = result

            if _is_rate_limit_error(result):
                print(
                    f"[{arm_name}/rep_{rep}/{case['case_id']}] Rate limit reached. Stopping this "
                    f"invocation cleanly rather than continuing through the remaining cases.",
                    file=sys.stderr,
                )
                rate_limited = True
                break

        # Preserve original case order; only cases attempted so far (existing
        # + newly run, in order, up to and including any rate-limit stop)
        # are written -- anything not yet attempted stays absent, to be
        # picked up correctly by cases_needing_run() on the next --resume.
        merged_results = [results_by_id[c["case_id"]] for c in cases if c["case_id"] in results_by_id]
        write_outputs(rep_dir, merged_results)
        rep_dirs.append(rep_dir)

        if rate_limited:
            raise RateLimitStop(f"Rate limit reached during {arm_name}/rep_{rep}.")

    return rep_dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the avatar_v1 baseline-vs-optimized experiment.")
    parser.add_argument(
        "--benchmark", default=DEFAULT_BENCHMARK, help=f"Benchmark to evaluate on (default: {DEFAULT_BENCHMARK})."
    )
    parser.add_argument("--output", default=None, help=f"Output root directory (default: {DEFAULT_OUTPUT_DIR}).")
    parser.add_argument(
        "--repetitions", type=int, default=DEFAULT_REPETITIONS, help="Independent repetitions per case per arm."
    )
    parser.add_argument("--arm", choices=("baseline", "optimized", "both"), default="both")
    parser.add_argument(
        "--optimized-instructions-file",
        default=None,
        help="Path to the optimized instructions text file (default: <output>/optimized_instructions.txt).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume a previously interrupted run: skip any (arm, repetition, case) that already has a "
            "valid completed result, and only (re)run what's missing or previously failed with an "
            "infrastructure error. Without this flag, the command refuses to run at all if any prior "
            "results are found, rather than risk silently overwriting completed experimental data."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = Path(args.output) if args.output else DEFAULT_OUTPUT_DIR
    instructions_path = (
        Path(args.optimized_instructions_file)
        if args.optimized_instructions_file
        else output_root / "optimized_instructions.txt"
    )

    arm_names = []
    if args.arm in ("baseline", "both"):
        arm_names.append("baseline")
    if args.arm in ("optimized", "both"):
        arm_names.append("optimized")

    if not args.resume:
        existing = existing_rep_dirs_with_results(output_root, arm_names, args.repetitions)
        if existing:
            existing_list = "\n".join(f"  {d}" for d in existing)
            raise RuntimeError(
                f"Existing results already found at:\n{existing_list}\n"
                "Refusing to proceed without --resume, to avoid silently overwriting completed "
                "experimental data. Pass --resume to continue this run, or move/remove the existing "
                "output directory first to start a genuinely fresh experiment."
            )

    cases = load_benchmark_cases(args.benchmark, DEFAULT_SNAPSHOT_ROOT)
    print(f"Loaded {len(cases)} case(s) from benchmark '{args.benchmark}'.")

    try:
        if "baseline" in arm_names:
            run_arm(
                "baseline", cases, output_root, args.repetitions, baseline_llm_client_factory, resume=args.resume
            )

        if "optimized" in arm_names:
            if not instructions_path.exists():
                raise FileNotFoundError(
                    f"Optimized instructions file not found: {instructions_path}. "
                    "Run the Comparator step and accept its guidance first (see src/labellens/comparator.py)."
                )
            optimized_instructions = instructions_path.read_text(encoding="utf-8")
            factory = optimized_llm_client_factory_for(optimized_instructions)
            run_arm("optimized", cases, output_root, args.repetitions, factory, resume=args.resume)
    except RateLimitStop as exc:
        print(f"\nStopped cleanly: {exc}", file=sys.stderr)
        print("Re-run the same command with --resume once the rate-limit window has reset.", file=sys.stderr)
        sys.exit(1)

    print(f"Done. Results written under {output_root}")


if __name__ == "__main__":
    main()
