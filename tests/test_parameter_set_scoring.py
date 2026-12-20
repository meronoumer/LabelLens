"""Tests for parameter_set_correct (src/labellens/parameter_set_scoring.py).

Entirely synthetic case/trajectory fixtures -- no Actor, no LLM, no
network, no API key anywhere in this file. Mirrors the shape scoring.py's
own tests use (hand-built dicts matching Trajectory.to_dict()'s steps
list), since score_parameter_set takes the same (case, trajectory) shapes
as scoring.score_case.
"""

from __future__ import annotations

from labellens.parameter_set_scoring import score_parameter_set


def make_step(tool_name: str, tool_input: dict) -> dict:
    return {"tool_name": tool_name, "tool_input": tool_input}


def make_trajectory(*steps: dict) -> dict:
    return {"steps": list(steps)}


# -- not applicable: case didn't opt in -------------------------------------


def test_not_applicable_when_case_declares_neither_field():
    case = {"case_id": "X"}
    trajectory = make_trajectory(make_step("get_recall_evidence", {"product_id": "p"}))
    assert score_parameter_set(case, trajectory) == {"parameter_set_correct": None}


def test_not_applicable_on_infrastructure_error():
    case = {"case_id": "X", "required_parameters": {"status": "current"}}
    assert score_parameter_set(case, {}, infrastructure_error="RateLimitError: boom") == {
        "parameter_set_correct": None
    }


# -- required-only cases (degrades to recall_parameters_correct's verdict) --


def test_required_only_all_present_and_correct_passes():
    case = {"case_id": "X", "required_parameters": {"batch": "L1301"}}
    trajectory = make_trajectory(make_step("get_recall_evidence", {"product_id": "p", "batch": "L1301"}))
    assert score_parameter_set(case, trajectory) == {"parameter_set_correct": True}


def test_required_parameter_missing_fails():
    case = {"case_id": "X", "required_parameters": {"batch": "L1301"}}
    trajectory = make_trajectory(make_step("get_recall_evidence", {"product_id": "p"}))
    assert score_parameter_set(case, trajectory) == {"parameter_set_correct": False}


def test_required_parameter_wrong_value_fails():
    case = {"case_id": "X", "required_parameters": {"batch": "L1301"}}
    trajectory = make_trajectory(make_step("get_recall_evidence", {"product_id": "p", "batch": "L1300"}))
    assert score_parameter_set(case, trajectory) == {"parameter_set_correct": False}


# -- forbidden parameters ----------------------------------------------------


def test_explicitly_forbidden_parameter_added_fails_even_with_required_correct():
    case = {
        "case_id": "S4",
        "required_parameters": {"status": "current"},
        "forbidden_parameters": ["package_type"],
    }
    trajectory = make_trajectory(
        make_step(
            "get_recall_evidence",
            {"product_id": "p", "status": "current", "package_type": "single-serve 2.71 fl oz"},
        )
    )
    assert score_parameter_set(case, trajectory) == {"parameter_set_correct": False}


def test_harmless_allowed_optional_parameter_does_not_fail():
    # S6-shaped: lot is mentioned in allowed_parameters for documentation
    # only, and is not in forbidden_parameters -- its presence must not
    # affect the verdict (open-world: not forbidden == tolerated).
    case = {
        "case_id": "S6",
        "required_parameters": {"status": "current"},
        "allowed_parameters": ["lot"],
    }
    trajectory = make_trajectory(
        make_step("get_recall_evidence", {"product_id": "p", "status": "current", "lot": "174250"})
    )
    assert score_parameter_set(case, trajectory) == {"parameter_set_correct": True}


def test_forbidden_parameter_with_null_value_does_not_count_as_present():
    # Matches ReActOrchestrator._map_arguments, which never forwards a null
    # optional argument to the real tool call in the first place.
    case = {
        "case_id": "X",
        "required_parameters": {"status": "current"},
        "forbidden_parameters": ["package_type"],
    }
    trajectory = make_trajectory(
        make_step("get_recall_evidence", {"product_id": "p", "status": "current", "package_type": None})
    )
    assert score_parameter_set(case, trajectory) == {"parameter_set_correct": True}


def test_unrelated_tool_input_key_has_no_effect():
    case = {"case_id": "X", "required_parameters": {"status": "current"}, "forbidden_parameters": ["package_type"]}
    trajectory = make_trajectory(
        make_step("get_recall_evidence", {"product_id": "p", "status": "current", "unrelated_note": "foo"})
    )
    assert score_parameter_set(case, trajectory) == {"parameter_set_correct": True}


def test_forbidden_parameter_alone_with_no_required_parameters_declared():
    # A case can declare forbidden_parameters without any required ones.
    case = {"case_id": "X", "forbidden_parameters": ["package_type"]}
    ok_trajectory = make_trajectory(make_step("get_recall_evidence", {"product_id": "p"}))
    bad_trajectory = make_trajectory(
        make_step("get_recall_evidence", {"product_id": "p", "package_type": "single-serve 2.71 fl oz"})
    )
    assert score_parameter_set(case, ok_trajectory) == {"parameter_set_correct": True}
    assert score_parameter_set(case, bad_trajectory) == {"parameter_set_correct": False}


# -- multiple calls -----------------------------------------------------------


def test_multiple_calls_passes_if_any_single_call_is_fully_appropriate():
    case = {
        "case_id": "X",
        "required_parameters": {"status": "current"},
        "forbidden_parameters": ["package_type"],
    }
    trajectory = make_trajectory(
        make_step(
            "get_recall_evidence",
            {"product_id": "p", "status": "current", "package_type": "single-serve 2.71 fl oz"},
        ),
        make_step("get_recall_evidence", {"product_id": "p", "status": "current"}),
    )
    assert score_parameter_set(case, trajectory) == {"parameter_set_correct": True}


def test_multiple_calls_fails_if_no_single_call_is_fully_appropriate():
    case = {
        "case_id": "X",
        "required_parameters": {"status": "current"},
        "forbidden_parameters": ["package_type"],
    }
    trajectory = make_trajectory(
        make_step(
            "get_recall_evidence",
            {"product_id": "p", "status": "current", "package_type": "single-serve 2.71 fl oz"},
        ),
        make_step("get_recall_evidence", {"product_id": "p", "package_type": "single-serve 2.71 fl oz"}),
    )
    assert score_parameter_set(case, trajectory) == {"parameter_set_correct": False}


def test_correct_parameter_appears_only_on_a_later_retry_passes():
    # Deliberate choice, matching recall_parameters_correct's own "any
    # call in the run" convention: this metric asks only "was an
    # appropriate call ever made," not "on which attempt." Attempt-count
    # cost is already visible via repeated_call_count/unnecessary_tool_call_count
    # in scoring.py -- not re-litigated here.
    case = {"case_id": "X", "required_parameters": {"batch": "L1301"}}
    trajectory = make_trajectory(
        make_step("get_recall_evidence", {"product_id": "p", "batch": "L1300"}),  # wrong first attempt
        make_step("get_recall_evidence", {"product_id": "p", "batch": "L1301"}),  # correct retry
    )
    assert score_parameter_set(case, trajectory) == {"parameter_set_correct": True}
