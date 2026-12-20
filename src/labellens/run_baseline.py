"""Experiment 1 baseline runner: executes every case in a benchmark's
benchmark_cases.json against the real, frozen ReAct Actor/orchestrator, saves
one complete trajectory per case, scores each case against its ground
truth, and writes per-case + aggregate results.

    python -m labellens.run_baseline --benchmark benchmark_v1 --output data/experiments/baseline_v1

Makes real, billed calls to the OpenAI API (one Actor run per case) --
this is a manual, deliberate command, never run by the automated test
suite (which injects a MockLLMClient instead; see tests/test_run_baseline.py).

Does not modify, regenerate, or read data/experiments/baseline_v1/config.json
-- that file records the frozen system configuration separately and is
left exactly as it is. Does not modify Actor behavior, SYSTEM_INSTRUCTIONS,
tool descriptions, orchestrator decision logic, or any benchmark_v1 data.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from labellens.agent.llm_client import LLMClient, OpenAILLMClient
from labellens.agent.react_actor import ReActActor
from labellens.agent.react_orchestrator import ReActOrchestrator
from labellens.scoring import aggregate, score_case

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SNAPSHOT_ROOT = REPO_ROOT / "data" / "snapshots"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "experiments" / "baseline_v1"


def load_benchmark_cases(benchmark: str, snapshot_root: Path = DEFAULT_SNAPSHOT_ROOT) -> list[dict]:
    path = snapshot_root / benchmark / "benchmark_cases.json"
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def run_benchmark(
    cases: list[dict],
    output_dir: Path,
    *,
    backend: str = "benchmark_v1",
    llm_client_factory: Optional[Callable[[], LLMClient]] = None,
) -> list[dict]:
    """Run every case, save its trajectory, and score it. Returns one scored
    result dict per case, in the same order as `cases`.

    A case whose run raises (network/auth/rate-limit -- an infrastructure
    failure, not an Actor decision) is recorded with `infrastructure_error`
    set and the batch continues with the next case, rather than aborting.

    `llm_client_factory` builds a fresh LLMClient for each case (default:
    a real OpenAILLMClient reading OPENAI_API_KEY/LABELLENS_LLM_MODEL from
    the environment). Injectable so tests can supply a MockLLMClient
    without touching the network.
    """
    if llm_client_factory is None:
        llm_client_factory = OpenAILLMClient

    trajectories_dir = output_dir / "trajectories"
    trajectories_dir.mkdir(parents=True, exist_ok=True)

    scored_results: list[dict] = []

    for case in cases:
        case_id = case["case_id"]
        try:
            actor = ReActActor(llm_client_factory())
            orchestrator = ReActOrchestrator(actor, backend=backend)
            _, trajectory, saved_path = orchestrator.run(case["question"], output_dir=trajectories_dir)
        except Exception as exc:  # infrastructure/system failure -- not an Actor outcome
            print(f"[{case_id}] INFRASTRUCTURE ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
            scored_results.append(score_case(case, {}, infrastructure_error=f"{type(exc).__name__}: {exc}"))
            continue

        final_path = trajectories_dir / f"{case_id}.json"
        saved_path.replace(final_path)

        trajectory_dict = trajectory.to_dict()
        result = score_case(case, trajectory_dict)
        scored_results.append(result)
        print(f"[{case_id}] {trajectory.final_status} (tools: {trajectory.tools_used})")

    return scored_results


def write_outputs(output_dir: Path, scored_results: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for result in scored_results:
            f.write(json.dumps(result) + "\n")

    _write_csv(output_dir / "results.csv", scored_results)

    aggregate_metrics = aggregate(scored_results)
    aggregate_metrics["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    with (output_dir / "aggregate_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(aggregate_metrics, f, indent=2)


def _write_csv(path: Path, scored_results: list[dict]) -> None:
    if not scored_results:
        path.write_text("")
        return
    fieldnames = list(scored_results[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in scored_results:
            row = {
                key: (json.dumps(value) if isinstance(value, (list, dict)) else value)
                for key, value in result.items()
            }
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Experiment 1 baseline against a frozen benchmark.")
    parser.add_argument(
        "--benchmark", default="benchmark_v1", help="Benchmark snapshot name under data/snapshots/ (default: benchmark_v1)."
    )
    parser.add_argument(
        "--output", default=None, help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output) if args.output else DEFAULT_OUTPUT_DIR

    cases = load_benchmark_cases(args.benchmark)
    print(f"Loaded {len(cases)} case(s) from benchmark '{args.benchmark}'.")

    scored_results = run_benchmark(cases, output_dir, backend=args.benchmark)
    write_outputs(output_dir, scored_results)

    infra_errors = sum(1 for r in scored_results if r.get("infrastructure_error"))
    print(f"Done. {len(scored_results)} case(s) scored, {infra_errors} infrastructure error(s).")
    print(f"Results written to {output_dir}")


if __name__ == "__main__":
    main()
