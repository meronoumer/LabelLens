"""Builds the avatar_v1 comparison artifact: baseline vs. optimized Actor,
per case, per repetition, and in aggregate.

Reuses `scoring.aggregate()` completely unmodified for every rollup here
-- this module adds no new scoring logic of its own, only reshapes
already-scored rows (from run_experiment.py's output) into a
baseline-vs-optimized view. No semantic-answer-correctness metric is
computed anywhere; `final_answer` and `expected_answer_class` are carried
through per case per repetition for manual review.
"""

from __future__ import annotations

import json
from pathlib import Path

from labellens.scoring import aggregate

# Every field this artifact reports per case per repetition. Deliberately
# does not include a semantic-answer-correctness field -- none is computed.
METRIC_FIELDS = [
    "actual_status",
    "outcome_correct",
    "abstention_correct",
    "product_id_correct",
    "required_tool_recall",
    "omitted_required_tools",
    "unnecessary_tools",
    "unnecessary_tool_call_count",
    "repeated_call_count",
    "exact_duplicate_call_count",
    "total_tool_calls",
    "recall_parameters_correct",
    "parameter_set_correct",
    "dependency_order_satisfied",
    "evidence_coverage",
    "final_answer",
    "expected_answer_class",
    "infrastructure_error",
]


def load_rep_results(rep_dir: Path) -> list[dict]:
    """Load one repetition's already-scored results.jsonl (one row per case)."""
    with (rep_dir / "results.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _by_case_id(rows: list[dict]) -> dict[str, dict]:
    return {row["case_id"]: row for row in rows}


def _case_repetitions(rep_rows: list[list[dict]], case_id: str) -> list[dict]:
    entries = []
    for rep_number, rows in enumerate(rep_rows, start=1):
        row = _by_case_id(rows).get(case_id)
        if row is None:
            continue
        entry = {"repetition": rep_number}
        entry.update({field: row.get(field) for field in METRIC_FIELDS})
        entries.append(entry)
    return entries


def _case_aggregate(rep_rows: list[list[dict]], case_id: str) -> dict:
    rows_for_case = [by_id[case_id] for rows in rep_rows if case_id in (by_id := _by_case_id(rows))]
    return aggregate(rows_for_case)


def build_comparison(
    baseline_rep_rows: list[list[dict]],
    optimized_rep_rows: list[list[dict]],
    case_ids: list[str],
) -> dict:
    """`baseline_rep_rows`/`optimized_rep_rows` are each a list of
    repetitions; each repetition is the parsed results.jsonl (one row per
    case) for that arm/repetition, in the exact shape `scoring.score_case`
    produces -- unmodified.
    """
    cases = [
        {
            "case_id": case_id,
            "baseline": {
                "repetitions": _case_repetitions(baseline_rep_rows, case_id),
                "aggregate": _case_aggregate(baseline_rep_rows, case_id),
            },
            "optimized": {
                "repetitions": _case_repetitions(optimized_rep_rows, case_id),
                "aggregate": _case_aggregate(optimized_rep_rows, case_id),
            },
        }
        for case_id in case_ids
    ]

    all_baseline_rows = [row for rows in baseline_rep_rows for row in rows]
    all_optimized_rows = [row for rows in optimized_rep_rows for row in rows]

    return {
        "cases": cases,
        "aggregate": {
            "baseline": aggregate(all_baseline_rows),
            "optimized": aggregate(all_optimized_rows),
        },
        "answer_correctness_note": (
            "final_answer and expected_answer_class are preserved per case per repetition for "
            "manual semantic review. No automated semantic-answer-correctness metric is computed "
            "here, consistent with scoring.py's existing answer_class_match=null policy."
        ),
    }


def build_comparison_from_dirs(
    baseline_rep_dirs: list[Path], optimized_rep_dirs: list[Path], case_ids: list[str]
) -> dict:
    baseline_rep_rows = [load_rep_results(d) for d in baseline_rep_dirs]
    optimized_rep_rows = [load_rep_results(d) for d in optimized_rep_dirs]
    return build_comparison(baseline_rep_rows, optimized_rep_rows, case_ids)
