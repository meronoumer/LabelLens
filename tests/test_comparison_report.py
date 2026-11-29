"""Tests for the comparison artifact builder (src/labellens/comparison_report.py).

Entirely synthetic score-row fixtures, shaped exactly like scoring.score_case()'s
real output -- no Actor, no API, no network anywhere in this file.
"""

from __future__ import annotations

import json

from labellens.comparison_report import build_comparison, build_comparison_from_dirs, load_rep_results


def make_row(
    case_id: str,
    *,
    outcome_correct=True,
    recall_parameters_correct=None,
    required_tool_recall=1.0,
    evidence_coverage=1.0,
    unnecessary_tool_call_count=0,
    repeated_call_count=0,
    dependency_order_satisfied=True,
    abstention_correct=True,
    final_answer="Yes.",
    expected_answer_class="yes",
    infrastructure_error=False,
) -> dict:
    return {
        "case_id": case_id,
        "category": "recall_parameter_mismatch",
        "actual_status": "answered",
        "outcome_correct": outcome_correct,
        "abstention_correct": abstention_correct,
        "required_tool_recall": required_tool_recall,
        "omitted_required_tools": [],
        "unnecessary_tools": [],
        "unnecessary_tool_call_count": unnecessary_tool_call_count,
        "repeated_call_count": repeated_call_count,
        "exact_duplicate_call_count": 0,
        "recall_parameters_correct": recall_parameters_correct,
        "dependency_order_satisfied": dependency_order_satisfied,
        "evidence_coverage": evidence_coverage,
        "final_answer": final_answer,
        "expected_answer_class": expected_answer_class,
        "infrastructure_error": infrastructure_error,
    }


def test_build_comparison_includes_every_case_and_every_repetition():
    baseline_reps = [
        [make_row("RECALL2_001", recall_parameters_correct=False)],
        [make_row("RECALL2_001", recall_parameters_correct=False)],
        [make_row("RECALL2_001", recall_parameters_correct=True)],
    ]
    optimized_reps = [
        [make_row("RECALL2_001", recall_parameters_correct=True)],
        [make_row("RECALL2_001", recall_parameters_correct=True)],
        [make_row("RECALL2_001", recall_parameters_correct=True)],
    ]

    comparison = build_comparison(baseline_reps, optimized_reps, ["RECALL2_001"])

    case = comparison["cases"][0]
    assert case["case_id"] == "RECALL2_001"
    assert len(case["baseline"]["repetitions"]) == 3
    assert len(case["optimized"]["repetitions"]) == 3
    assert [r["repetition"] for r in case["baseline"]["repetitions"]] == [1, 2, 3]


def test_build_comparison_per_case_aggregate_reflects_the_rate_across_repetitions():
    baseline_reps = [
        [make_row("RECALL2_001", recall_parameters_correct=False)],
        [make_row("RECALL2_001", recall_parameters_correct=False)],
        [make_row("RECALL2_001", recall_parameters_correct=True)],
    ]
    optimized_reps = [
        [make_row("RECALL2_001", recall_parameters_correct=True)] for _ in range(3)
    ]

    comparison = build_comparison(baseline_reps, optimized_reps, ["RECALL2_001"])

    case = comparison["cases"][0]
    assert case["baseline"]["aggregate"]["recall_parameters_correct_rate"] == 1 / 3
    assert case["optimized"]["aggregate"]["recall_parameters_correct_rate"] == 1.0


def test_build_comparison_dataset_level_aggregate_covers_all_cases_and_reps():
    baseline_reps = [
        [make_row("A", outcome_correct=True), make_row("B", outcome_correct=False)] for _ in range(3)
    ]
    optimized_reps = [
        [make_row("A", outcome_correct=True), make_row("B", outcome_correct=True)] for _ in range(3)
    ]

    comparison = build_comparison(baseline_reps, optimized_reps, ["A", "B"])

    assert comparison["aggregate"]["baseline"]["scored_cases"] == 6  # 2 cases x 3 reps
    assert comparison["aggregate"]["baseline"]["outcome_correct_rate"] == 0.5
    assert comparison["aggregate"]["optimized"]["outcome_correct_rate"] == 1.0


def test_final_answer_and_expected_answer_class_are_preserved_not_scored():
    baseline_reps = [[make_row("A", final_answer="Yes, it does.", expected_answer_class="yes")]]
    optimized_reps = [[make_row("A", final_answer="No, it does not.", expected_answer_class="yes")]]

    comparison = build_comparison(baseline_reps, optimized_reps, ["A"])

    baseline_rep = comparison["cases"][0]["baseline"]["repetitions"][0]
    optimized_rep = comparison["cases"][0]["optimized"]["repetitions"][0]
    assert baseline_rep["final_answer"] == "Yes, it does."
    assert optimized_rep["final_answer"] == "No, it does not."
    assert baseline_rep["expected_answer_class"] == "yes"
    assert "semantic_answer_correct" not in baseline_rep  # no invented metric
    assert "answer_class_match" not in baseline_rep


def test_load_rep_results_reads_a_results_jsonl_file(tmp_path):
    rep_dir = tmp_path / "rep_1"
    rep_dir.mkdir()
    rows = [make_row("A"), make_row("B")]
    with (rep_dir / "results.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    loaded = load_rep_results(rep_dir)

    assert len(loaded) == 2
    assert {r["case_id"] for r in loaded} == {"A", "B"}


def test_build_comparison_from_dirs_reads_real_files(tmp_path):
    for arm, correct in (("baseline", False), ("optimized", True)):
        rep_dir = tmp_path / arm / "rep_1"
        rep_dir.mkdir(parents=True)
        row = make_row("A", recall_parameters_correct=correct)
        with (rep_dir / "results.jsonl").open("w") as f:
            f.write(json.dumps(row) + "\n")

    comparison = build_comparison_from_dirs(
        [tmp_path / "baseline" / "rep_1"], [tmp_path / "optimized" / "rep_1"], ["A"]
    )

    assert comparison["cases"][0]["baseline"]["repetitions"][0]["recall_parameters_correct"] is False
    assert comparison["cases"][0]["optimized"]["repetitions"][0]["recall_parameters_correct"] is True
