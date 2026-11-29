"""The avatar_v1 experiment runner: runs benchmark_v2 against both the
baseline Actor (frozen SYSTEM_INSTRUCTIONS) and the optimized Actor
(SYSTEM_INSTRUCTIONS + accepted Comparator guidance), 3 independent
repetitions each, in fully separated output directories.

    python -m labellens.run_experiment --repetitions 3 --arm both

Reuses run_baseline.py's `run_benchmark`/`write_outputs` completely
unmodified -- this file only supplies the repetition loop and the
baseline-vs-optimized LLMClient factories. The two arms differ *only* in
which `instructions` string is passed to OpenAILLMClient; model, tools,
runtime, benchmark, and scorer are identical for both.

Makes real, billed OpenAI API calls -- 3 reps x 8 cases per arm. Never
run by the automated test suite (which injects MockLLMClient; see
tests/test_run_experiment.py) and never run automatically by any other
script in this codebase.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Optional

from labellens.agent.llm_client import LLMClient, OpenAILLMClient
from labellens.run_baseline import DEFAULT_SNAPSHOT_ROOT, load_benchmark_cases, run_benchmark, write_outputs

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "experiments" / "avatar_v1"
DEFAULT_BENCHMARK = "benchmark_v2"
DEFAULT_EVIDENCE_BACKEND = "benchmark_v1"  # benchmark_v2 has no evidence of its own -- see its manifest.json
DEFAULT_REPETITIONS = 3


def baseline_llm_client_factory() -> LLMClient:
    """No instructions override -- the frozen SYSTEM_INSTRUCTIONS, unchanged."""
    return OpenAILLMClient()


def optimized_llm_client_factory_for(instructions: str) -> Callable[[], LLMClient]:
    """Returns a zero-arg factory building an Actor that differs from the
    baseline *only* in which instructions string it's given."""

    def factory() -> LLMClient:
        return OpenAILLMClient(instructions=instructions)

    return factory


def run_arm(
    arm_name: str,
    cases: list[dict],
    output_root: Path,
    repetitions: int,
    llm_client_factory: Callable[[], LLMClient],
    backend: str = DEFAULT_EVIDENCE_BACKEND,
) -> list[Path]:
    """Run `repetitions` independent passes over `cases` for one arm
    (baseline or optimized), each in its own rep_N/ subdirectory.
    Returns the list of rep output directories.
    """
    rep_dirs = []
    for rep in range(1, repetitions + 1):
        rep_dir = output_root / arm_name / f"rep_{rep}"
        print(f"=== {arm_name} / rep_{rep} ===")
        scored_results = run_benchmark(cases, rep_dir, backend=backend, llm_client_factory=llm_client_factory)
        write_outputs(rep_dir, scored_results)
        rep_dirs.append(rep_dir)
    return rep_dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the avatar_v1 baseline-vs-optimized experiment.")
    parser.add_argument("--benchmark", default=DEFAULT_BENCHMARK, help=f"Benchmark to evaluate on (default: {DEFAULT_BENCHMARK}).")
    parser.add_argument("--output", default=None, help=f"Output root directory (default: {DEFAULT_OUTPUT_DIR}).")
    parser.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS, help="Independent repetitions per case per arm.")
    parser.add_argument("--arm", choices=("baseline", "optimized", "both"), default="both")
    parser.add_argument(
        "--optimized-instructions-file",
        default=None,
        help="Path to the optimized instructions text file (default: <output>/optimized_instructions.txt).",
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

    cases = load_benchmark_cases(args.benchmark, DEFAULT_SNAPSHOT_ROOT)
    print(f"Loaded {len(cases)} case(s) from benchmark '{args.benchmark}'.")

    if args.arm in ("baseline", "both"):
        run_arm("baseline", cases, output_root, args.repetitions, baseline_llm_client_factory)

    if args.arm in ("optimized", "both"):
        if not instructions_path.exists():
            raise FileNotFoundError(
                f"Optimized instructions file not found: {instructions_path}. "
                "Run the Comparator step and accept its guidance first (see src/labellens/comparator.py)."
            )
        optimized_instructions = instructions_path.read_text(encoding="utf-8")
        factory = optimized_llm_client_factory_for(optimized_instructions)
        run_arm("optimized", cases, output_root, args.repetitions, factory)

    print(f"Done. Results written under {output_root}")


if __name__ == "__main__":
    main()
