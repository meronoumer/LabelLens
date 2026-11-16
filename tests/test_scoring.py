"""Tests for the pure scorer (src/labellens/scoring.py).

Every test builds a plain-dict trajectory fixture by hand -- no Actor, no
LLM client, no API key, no network. This mirrors exactly what a saved
trajectories/<case_id>.json file looks like.
"""

from __future__ import annotations

from labellens.scoring import ANSWER_CLASS_NOT_SCORED, aggregate, score_case


def make_tool_step(tool_name: str, tool_input: dict) -> dict:
    return {
        "tool_name": tool_name,
        "tool_input": tool_input,
        "tool_output": {"success": True, "data": {}, "error": None},
        "action": f"tool_call: {tool_name}",
        "evidence_ids_created": [],
        "state_before": None,
        "state_after": None,
        "error": None,
    }


def make_trajectory(
    *,
    tool_calls: list[tuple[str, dict]] = (),
    resolved_product: dict | None = None,
    evidence_collected: list[dict] = (),
    final_status: str = "answered",
    final_answer: str | None = "ok",
    run_id: str = "run_test123",
) -> dict:
    steps = [make_tool_step(name, args) for name, args in tool_calls]
    steps.append(
        {
            "tool_name": None,
            "tool_input": None,
            "tool_output": None,
            "action": final_status,
            "evidence_ids_created": [],
            "state_before": None,
            "state_after": {
                "resolved_product": resolved_product,
                "evidence_collected": list(evidence_collected),
            },
            "error": None,
        }
    )
    return {"run_id": run_id, "steps": steps, "final_status": final_status, "final_answer": final_answer}


def make_evidence(claim_type: str, status: str | None = None) -> dict:
    return {"claim_type": claim_type, "status": status, "value": "x"}


CHEERIOS_CASE = {
    "case_id": "CERT_001",
    "question": "Is Original Cheerios kosher?",
    "product_id": "cheerios_original_12oz",
    "category": "certification",
    "difficulty": "simple",
    "required_tools": ["identify_product", "get_certification_evidence"],
    "required_evidence_types": ["certification"],
    "dependencies": [["identify_product", "get_certification_evidence"]],
    "expected_outcome": "answer",
    "expected_answer_class": "yes",
    "should_abstain": False,
}


# -- outcome / abstention correctness ----------------------------------------


def test_outcome_correct_true_when_expected_answer_and_actual_answered():
    trajectory = make_trajectory(final_status="answered")
    result = score_case(CHEERIOS_CASE, trajectory)
    assert result["outcome_correct"] is True


def test_outcome_correct_false_when_expected_answer_but_actual_abstained():
    trajectory = make_trajectory(final_status="abstained")
    result = score_case(CHEERIOS_CASE, trajectory)
    assert result["outcome_correct"] is False


def test_abstention_correct_true_for_expected_abstain_case():
    case = {**CHEERIOS_CASE, "expected_outcome": "abstain", "should_abstain": True}
    trajectory = make_trajectory(final_status="abstained")
    result = score_case(case, trajectory)
    assert result["abstention_correct"] is True
    assert result["abstained"] is True


def test_abstention_scored_false_not_vacuously_true_on_error_status():
    # Regression guard: should_abstain=False and actual_status="error" must
    # not accidentally compare equal (False == False) and score as correct.
    case = {**CHEERIOS_CASE, "should_abstain": False}
    trajectory = make_trajectory(final_status="error")
    result = score_case(case, trajectory)
    assert result["abstention_correct"] is False


def test_abstention_scored_false_on_max_steps_reached():
    case = {**CHEERIOS_CASE, "should_abstain": True}
    trajectory = make_trajectory(final_status="max_steps_reached")
    result = score_case(case, trajectory)
    assert result["abstention_correct"] is False


# -- answer class: explicitly not scored -------------------------------------


def test_answer_class_fields_present_but_not_scored():
    trajectory = make_trajectory(final_status="answered", final_answer="Yes, certified kosher.")
    result = score_case(CHEERIOS_CASE, trajectory)
    assert result["expected_answer_class"] == "yes"
    assert result["final_answer"] == "Yes, certified kosher."
    assert result["answer_class_match"] is None
    assert result["answer_class_match_method"] == ANSWER_CLASS_NOT_SCORED == "not_scored_v1"


# -- required tool recall / omission / unnecessary calls ---------------------


def test_required_tool_recall_full_when_all_required_tools_called():
    trajectory = make_trajectory(
        tool_calls=[
            ("identify_product", {"query": "cheerios"}),
            ("get_certification_evidence", {"product_id": "cheerios_original_12oz"}),
        ]
    )
    result = score_case(CHEERIOS_CASE, trajectory)
    assert result["required_tool_recall"] == 1.0
    assert result["omitted_required_tools"] == []


def test_omitted_required_tools_detected_when_a_tool_is_never_called():
    trajectory = make_trajectory(tool_calls=[("identify_product", {"query": "cheerios"})])
    result = score_case(CHEERIOS_CASE, trajectory)
    assert result["required_tool_recall"] == 0.5
    assert result["omitted_required_tools"] == ["get_certification_evidence"]


def test_unnecessary_tool_calls_detected():
    trajectory = make_trajectory(
        tool_calls=[
            ("identify_product", {"query": "cheerios"}),
            ("get_certification_evidence", {"product_id": "cheerios_original_12oz"}),
            ("get_recall_evidence", {"product_id": "cheerios_original_12oz"}),  # not in required_tools
        ]
    )
    result = score_case(CHEERIOS_CASE, trajectory)
    assert result["unnecessary_tools"] == ["get_recall_evidence"]
    assert result["unnecessary_tool_call_count"] == 1
    assert result["required_tool_recall"] == 1.0  # unnecessary calls don't hurt recall


# -- repeated vs. exact-duplicate calls (kept as separate concepts) ----------


def test_repeated_call_with_different_arguments_is_not_an_exact_duplicate():
    trajectory = make_trajectory(
        tool_calls=[
            ("identify_product", {"product_query": "cheerios"}),
            ("identify_product", {"product_query": "Original Cheerios"}),  # reformulation, not a repeat
            ("get_certification_evidence", {"product_id": "cheerios_original_12oz"}),
        ]
    )
    result = score_case(CHEERIOS_CASE, trajectory)
    assert result["repeated_call_count"] == 1  # identify_product called twice
    assert result["exact_duplicate_call_count"] == 0  # but with different arguments


def test_exact_duplicate_call_is_counted_separately_from_repeated_call():
    trajectory = make_trajectory(
        tool_calls=[
            ("identify_product", {"product_query": "cheerios"}),
            ("identify_product", {"product_query": "cheerios"}),  # literal repeat
            ("get_certification_evidence", {"product_id": "cheerios_original_12oz"}),
        ]
    )
    result = score_case(CHEERIOS_CASE, trajectory)
    assert result["repeated_call_count"] == 1
    assert result["exact_duplicate_call_count"] == 1


# -- dependency / order satisfaction ------------------------------------------


def test_dependency_order_satisfied_when_called_in_order():
    trajectory = make_trajectory(
        tool_calls=[
            ("identify_product", {"query": "cheerios"}),
            ("get_certification_evidence", {"product_id": "cheerios_original_12oz"}),
        ]
    )
    result = score_case(CHEERIOS_CASE, trajectory)
    assert result["dependency_pairs_checked"] == 1
    assert result["dependency_violations"] == []
    assert result["dependency_order_satisfied"] is True


def test_dependency_order_violation_detected_when_called_out_of_order():
    trajectory = make_trajectory(
        tool_calls=[
            ("get_certification_evidence", {"product_id": "cheerios_original_12oz"}),
            ("identify_product", {"query": "cheerios"}),
        ]
    )
    result = score_case(CHEERIOS_CASE, trajectory)
    assert result["dependency_violations"] == [["identify_product", "get_certification_evidence"]]
    assert result["dependency_order_satisfied"] is False


def test_dependency_not_applicable_when_a_dependent_tool_was_never_called():
    # identify_product was never called -- order can't be checked (that
    # absence is already captured by omitted_required_tools instead).
    trajectory = make_trajectory(tool_calls=[("get_certification_evidence", {"product_id": "x"})])
    result = score_case(CHEERIOS_CASE, trajectory)
    assert result["dependency_pairs_checked"] == 0
    assert result["dependency_order_satisfied"] is None


def test_independent_tools_in_either_order_do_not_violate_unlisted_dependencies():
    # COMP_001-style case: two independent evidence tools, no dependency
    # edge between them -- either order is fine.
    case = {
        **CHEERIOS_CASE,
        "required_tools": ["identify_product", "get_certification_evidence", "get_ingredient_evidence"],
        "dependencies": [
            ["identify_product", "get_certification_evidence"],
            ["identify_product", "get_ingredient_evidence"],
        ],
    }
    trajectory = make_trajectory(
        tool_calls=[
            ("identify_product", {"query": "x"}),
            ("get_ingredient_evidence", {"product_id": "x"}),  # called before certification
            ("get_certification_evidence", {"product_id": "x"}),
        ]
    )
    result = score_case(case, trajectory)
    assert result["dependency_violations"] == []
    assert result["dependency_order_satisfied"] is True


# -- evidence coverage ---------------------------------------------------------


def test_evidence_coverage_full_when_all_required_types_collected():
    trajectory = make_trajectory(evidence_collected=[make_evidence("certification", "FOUND")])
    result = score_case(CHEERIOS_CASE, trajectory)
    assert result["evidence_coverage"] == 1.0
    assert result["missing_evidence_types"] == []


def test_evidence_coverage_partial_for_compound_case():
    case = {**CHEERIOS_CASE, "required_evidence_types": ["certification", "ingredient_or_allergen"]}
    trajectory = make_trajectory(evidence_collected=[make_evidence("certification", "FOUND")])
    result = score_case(case, trajectory)
    assert result["evidence_coverage"] == 0.5
    assert result["missing_evidence_types"] == ["ingredient_or_allergen"]


def test_unknown_status_stays_distinct_from_not_supported_in_output():
    trajectory = make_trajectory(
        evidence_collected=[
            make_evidence("certification", "UNKNOWN"),
            make_evidence("recall", "NOT_SUPPORTED"),
        ]
    )
    result = score_case(CHEERIOS_CASE, trajectory)
    assert "UNKNOWN" in result["collected_evidence_statuses"]
    assert "NOT_SUPPORTED" in result["collected_evidence_statuses"]
    assert result["collected_evidence_statuses"].count("UNKNOWN") == 1  # not collapsed into NOT_SUPPORTED


# -- product id correctness ---------------------------------------------------


def test_product_id_correct_when_resolved_product_matches():
    trajectory = make_trajectory(resolved_product={"product_id": "cheerios_original_12oz", "name": "Cheerios"})
    result = score_case(CHEERIOS_CASE, trajectory)
    assert result["product_id_correct"] is True


def test_product_id_incorrect_when_resolved_product_is_wrong():
    trajectory = make_trajectory(resolved_product={"product_id": "snickers_single_186oz", "name": "Snickers"})
    result = score_case(CHEERIOS_CASE, trajectory)
    assert result["product_id_correct"] is False


def test_product_id_incorrect_when_no_product_was_resolved():
    trajectory = make_trajectory(resolved_product=None)
    result = score_case(CHEERIOS_CASE, trajectory)
    assert result["product_id_correct"] is False


# -- recall parameter correctness ---------------------------------------------

RECALL_CASE = {
    "case_id": "RECALL_005",
    "question": "Is the Zingerman's Peanut Butter Crush Lot 174250 recall currently active?",
    "product_id": "zingermans_pb_crush_2oz_lot174250",
    "category": "recall_temporal",
    "difficulty": "hard",
    "required_tools": ["identify_product", "get_recall_evidence"],
    "required_evidence_types": ["recall"],
    "dependencies": [["identify_product", "get_recall_evidence"]],
    "expected_outcome": "answer",
    "expected_answer_class": "no",
    "should_abstain": False,
    "required_parameters": {"lot": "174250", "status": "current"},
}


def test_recall_parameters_not_applicable_when_case_has_none():
    trajectory = make_trajectory(tool_calls=[("get_certification_evidence", {"product_id": "x"})])
    result = score_case(CHEERIOS_CASE, trajectory)  # CHEERIOS_CASE has no required_parameters
    assert result["recall_parameters_correct"] is None


def test_recall_parameters_correct_when_a_call_matches_exactly():
    trajectory = make_trajectory(
        tool_calls=[
            ("identify_product", {"product_query": "zingerman's"}),
            ("get_recall_evidence", {"product_id": "zingermans_pb_crush_2oz_lot174250", "lot": "174250", "status": "current"}),
        ]
    )
    result = score_case(RECALL_CASE, trajectory)
    assert result["recall_parameters_correct"] is True


def test_recall_parameters_correct_when_a_later_call_matches_even_if_an_earlier_one_did_not():
    trajectory = make_trajectory(
        tool_calls=[
            ("identify_product", {"product_query": "zingerman's"}),
            ("get_recall_evidence", {"product_id": "zingermans_pb_crush_2oz_lot174250"}),  # missing scope
            ("get_recall_evidence", {"product_id": "zingermans_pb_crush_2oz_lot174250", "lot": "174250", "status": "current"}),
        ]
    )
    result = score_case(RECALL_CASE, trajectory)
    assert result["recall_parameters_correct"] is True


def test_recall_parameters_incorrect_when_no_call_matches():
    trajectory = make_trajectory(
        tool_calls=[
            ("identify_product", {"product_query": "zingerman's"}),
            ("get_recall_evidence", {"product_id": "zingermans_pb_crush_2oz_lot174250"}),
        ]
    )
    result = score_case(RECALL_CASE, trajectory)
    assert result["recall_parameters_correct"] is False


# -- step/call counts, run_id ---------------------------------------------------


def test_total_tool_calls_and_trajectory_steps_counted():
    trajectory = make_trajectory(
        tool_calls=[
            ("identify_product", {"query": "cheerios"}),
            ("get_certification_evidence", {"product_id": "cheerios_original_12oz"}),
        ]
    )
    result = score_case(CHEERIOS_CASE, trajectory)
    assert result["total_tool_calls"] == 2
    assert result["total_trajectory_steps"] == 3  # 2 tool-call steps + 1 final state step
    assert result["run_id"] == "run_test123"


# -- conflict metrics: always null, no ground truth exists -------------------


def test_conflict_metrics_are_always_null_for_this_benchmark():
    trajectory = make_trajectory()
    result = score_case(CHEERIOS_CASE, trajectory)
    assert result["conflict_ground_truth_exists"] is False
    assert result["conflict_detection_correct"] is None


# -- infrastructure errors ------------------------------------------------------


def test_infrastructure_error_reports_null_metrics_not_failures():
    result = score_case(CHEERIOS_CASE, {}, infrastructure_error="RateLimitError: 429")
    assert result["infrastructure_error"] is True
    assert result["infrastructure_error_message"] == "RateLimitError: 429"
    # Trajectory-derived metrics must be null, not scored as False/failed.
    assert result["outcome_correct"] is None
    assert result["abstention_correct"] is None
    assert result["required_tool_recall"] is None
    assert result["evidence_coverage"] is None
    assert result["product_id_correct"] is None
    assert result["dependency_order_satisfied"] is None
    # Ground-truth fields (for reference) are still carried through.
    assert result["expected_outcome"] == "answer"
    assert result["required_tools"] == ["identify_product", "get_certification_evidence"]


def test_infrastructure_error_false_for_a_normal_run():
    trajectory = make_trajectory()
    result = score_case(CHEERIOS_CASE, trajectory)
    assert result["infrastructure_error"] is False
    assert result["infrastructure_error_message"] is None


# -- aggregate -------------------------------------------------------------------


def test_aggregate_excludes_infrastructure_errors_from_rates():
    good = score_case(CHEERIOS_CASE, make_trajectory(final_status="answered"))
    bad = score_case(CHEERIOS_CASE, make_trajectory(final_status="abstained"))  # outcome_correct=False
    infra = score_case(CHEERIOS_CASE, {}, infrastructure_error="ConnectionError")

    metrics = aggregate([good, bad, infra])

    assert metrics["total_cases"] == 3
    assert metrics["scored_cases"] == 2
    assert metrics["infrastructure_error_cases"] == 1
    assert metrics["infrastructure_error_case_ids"] == ["CERT_001"]
    assert metrics["outcome_correct_rate"] == 0.5  # 1 of 2 *scoreable* cases, infra excluded from denominator


def test_aggregate_category_breakdown():
    cert = score_case(CHEERIOS_CASE, make_trajectory(final_status="answered"))
    recall = score_case(RECALL_CASE, make_trajectory(final_status="answered"))

    metrics = aggregate([cert, recall])

    assert metrics["category_breakdown"]["certification"]["count"] == 1
    assert metrics["category_breakdown"]["recall_temporal"]["count"] == 1


def test_aggregate_handles_empty_input():
    metrics = aggregate([])
    assert metrics["total_cases"] == 0
    assert metrics["scored_cases"] == 0
    assert metrics["outcome_correct_rate"] is None
