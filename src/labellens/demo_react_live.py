"""Run one live query through the real OpenAI-backed ReAct Actor.

    python -m labellens.demo_react_live
    python -m labellens.demo_react_live "Does Example Protein Bar contain milk?"
    python -m labellens.demo_react_live --data-backend benchmark_v1 "Is Original Cheerios kosher?"

Requires OPENAI_API_KEY. This makes real, billed calls to the OpenAI API —
it is a manual demo only and is never run by the automated test suite
(which uses MockLLMClient exclusively; see demo_react.py).

--data-backend selects which data the tools read: "fixture" (default,
the synthetic data/fixtures/products.json) or "benchmark_v1" (the frozen
research snapshot in data/snapshots/benchmark_v1/). This only changes
where tools look up data -- the Actor still independently chooses which
tool(s) to call for whatever you type.
"""

from __future__ import annotations

import argparse
import os
import sys

from labellens.agent.llm_client import DEFAULT_MODEL, OpenAILLMClient
from labellens.agent.react_actor import ReActActor
from labellens.agent.react_orchestrator import ReActOrchestrator
from labellens.trajectory.models import Trajectory

DEFAULT_QUERY = "Does Example Protein Bar contain milk?"


def print_trajectory(trajectory: Trajectory) -> None:
    for step in trajectory.steps:
        if step.action.startswith("actor_decision:"):
            decision_summary = step.action.split(":", 1)[1].strip()
            print(f"Decision: {decision_summary}")
            print(f"Action: {step.tool_input['action']}")
            print(f"Arguments: {step.tool_input['arguments']}")
        elif step.action.startswith("tool_call:"):
            print(f"Observation: {step.tool_output}")
            print()
        elif step.action in ("finish", "abstain"):
            print(f"Observation: {step.action} -> {trajectory.final_answer}")
            print()
        elif step.action.startswith("terminated:"):
            print(f"Observation: {step.action}")
            print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one live query through the real OpenAI-backed ReAct Actor.")
    parser.add_argument(
        "--data-backend",
        choices=("fixture", "benchmark_v1"),
        default="fixture",
        help="Which data the tools read from (default: fixture).",
    )
    parser.add_argument("query", nargs="*", help="The question to ask. If omitted, you'll be prompted.")
    return parser.parse_args()


def read_query(args: argparse.Namespace) -> str:
    if args.query:
        return " ".join(args.query)
    typed = input(f"Query [{DEFAULT_QUERY}]: ").strip()
    return typed or DEFAULT_QUERY


def main() -> None:
    args = parse_args()  # parsed first so --help works even without an API key set

    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set. This demo needs a real OpenAI API key to run.")
        print("Set it, optionally choose a model, then re-run:")
        print('  export OPENAI_API_KEY="sk-..."')
        print(f'  export LABELLENS_LLM_MODEL="{DEFAULT_MODEL}"   # optional, this is already the default')
        print("  python -m labellens.demo_react_live")
        sys.exit(1)

    query = read_query(args)
    actor = ReActActor(OpenAILLMClient())
    orchestrator = ReActOrchestrator(actor, backend=args.data_backend)

    print("DATA BACKEND")
    print(f"  {args.data_backend}")
    print("QUERY")
    print(f"  {query}")
    print()

    state, trajectory, saved_path = orchestrator.run(query)

    print_trajectory(trajectory)
    print("FINAL STATUS")
    print(f"  {state.status.value.upper()}")
    print("FINAL ANSWER")
    print(f"  {state.final_answer}")
    print("TRAJECTORY SAVED")
    print(f"  {saved_path}")


if __name__ == "__main__":
    main()
