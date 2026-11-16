"""Pure scoring functions for Experiment 1 (baseline_v1).

`score_case` compares one saved Trajectory (as a plain dict -- exactly
what's written to trajectories/<case_id>.json, i.e. `Trajectory.to_dict()`)
against one case from benchmark_cases.json. Deliberately takes plain
dicts, not live AgentState/Trajectory objects, so scoring works identically
whether the trajectory came from a live run or was loaded back from disk,
and is testable with hand-built fixtures -- no Actor, no API key, no
network involved anywhere in this module.

Two things benchmark_v1 does not currently define a comparison rule for,
by design, not oversight:

- `expected_answer_class` (free-text semantic class) vs. the Actor's
  free-text `final_answer` -- there is no field or rule in the benchmark
  specifying how to map one to the other, so this is NOT auto-scored.
  Both values are carried through in the output for manual review;
  `answer_class_match` is always None and `answer_class_match_method` is
  always ANSWER_CLASS_NOT_SCORED.
- Conflict detection -- no case in benchmark_v1 carries conflict ground
  truth, so `conflict_detection_correct` is always None and
  `conflict_ground_truth_exists` is always False.

Everything else here is a direct, unambiguous comparison against an
existing benchmark field. Nothing is inferred or guessed.
"""

from __future__ import annotations

from collections import Counter
from typing import Optional

ANSWER_CLASS_NOT_SCORED = "not_scored_v1"

ANSWERED_STATUSES = {"answered"}
ABSTAINED_STATUSES = {"abstained"}


def score_case(case: dict, trajectory: dict, *, infrastructure_error: Optional[str] = None) -> dict:
    """Score one benchmark case against its actual trajectory.

    If `infrastructure_error` is given, the run never produced a usable
    trajectory (e.g. a network/auth/rate-limit failure propagating out of
    the LLM client -- not an Actor decision). Every trajectory-derived
    metric is then reported as not_applicable (None) rather than scored
    as a failure, and `infrastructure_error` is True.
    """
    base = {
        "case_id": case["case_id"],
        "category": case.get("category"),
        "difficulty": case.get("difficulty"),
        "question": case.get("question"),
        "product_id": case.get("product_id"),
        "infrastructure_error": infrastructure_error is not None,
        "infrastructure_error_message": infrastructure_error,
        "expected_outcome": case.get("expected_outcome"),
        "expected_answer_class": case.get("expected_answer_class"),
        "answer_class_match": None,
        "answer_class_match_method": ANSWER_CLASS_NOT_SCORED,
        "should_abstain": case.get("should_abstain"),
        "required_tools": case.get("required_tools") or [],
        "required_evidence_types": case.get("required_evidence_types") or [],
        "required_parameters": case.get("required_parameters"),
        "conflict_ground_truth_exists": False,
        "conflict_detection_correct": None,
    }

    if infrastructure_error is not None:
        return {**base, **_not_applicable_metrics()}

    tool_steps = _tool_call_steps(trajectory)
    tools_called_sequence = [step["tool_name"] for step in tool_steps]
    final_state = _final_state(trajectory)
    actual_status = trajectory.get("final_status")

    return {
        **base,
        "actual_status": actual_status,
        "outcome_correct": _score_outcome(case, actual_status),
        "final_answer": trajectory.get("final_answer"),
        "abstained": actual_status in ABSTAINED_STATUSES if actual_status is not None else None,
        "abstention_correct": _score_abstention(case, actual_status),
        **_score_tool_usage(case, tools_called_sequence, tool_steps),
        "product_id_correct": _score_product_id(case, final_state),
        **_score_recall_parameters(case, tool_steps),
        **_score_dependencies(case, tools_called_sequence),
        **_score_evidence_coverage(case, final_state),
        "total_tool_calls": len(tool_steps),
        "total_trajectory_steps": len(trajectory.get("steps", [])),
        "run_id": trajectory.get("run_id"),
    }


def aggregate(scores: list[dict]) -> dict:
    """Dataset-level rollup over a list of score_case() results."""
    scoreable = [s for s in scores if not s.get("infrastructure_error")]
    infra_errors = [s for s in scores if s.get("infrastructure_error")]

    per_category: dict[str, list[dict]] = {}
    for s in scoreable:
        per_category.setdefault(s.get("category") or "unknown", []).append(s)

    return {
        "total_cases": len(scores),
        "scored_cases": len(scoreable),
        "infrastructure_error_cases": len(infra_errors),
        "infrastructure_error_case_ids": [s["case_id"] for s in infra_errors],
        "outcome_correct_rate": _boolean_rate(scoreable, "outcome_correct"),
        "abstention_correct_rate": _boolean_rate(scoreable, "abstention_correct"),
        "product_id_correct_rate": _boolean_rate(scoreable, "product_id_correct"),
        "recall_parameters_correct_rate": _boolean_rate(scoreable, "recall_parameters_correct"),
        "dependency_order_satisfied_rate": _boolean_rate(scoreable, "dependency_order_satisfied"),
        "mean_required_tool_recall": _mean(scoreable, "required_tool_recall"),
        "mean_evidence_coverage": _mean(scoreable, "evidence_coverage"),
        "total_unnecessary_tool_calls": _total(scoreable, "unnecessary_tool_call_count"),
        "total_repeated_tool_calls": _total(scoreable, "repeated_call_count"),
        "total_exact_duplicate_calls": _total(scoreable, "exact_duplicate_call_count"),
        "total_tool_calls_across_cases": _total(scoreable, "total_tool_calls"),
        "total_trajectory_steps_across_cases": _total(scoreable, "total_trajectory_steps"),
        "answer_class_scoring": (
            "not_scored_v1 -- expected_answer_class and final_answer are carried through per case "
            "for manual review; no automated comparison rule is defined yet."
        ),
        "conflict_detection_scoring": (
            "no case in this benchmark carries conflict ground truth; conflict_detection_correct "
            "is null for every case."
        ),
        "category_breakdown": {
            category: {
                "count": len(items),
                "outcome_correct_rate": _boolean_rate(items, "outcome_correct"),
                "mean_required_tool_recall": _mean(items, "required_tool_recall"),
                "mean_evidence_coverage": _mean(items, "evidence_coverage"),
            }
            for category, items in per_category.items()
        },
    }


# -- trajectory extraction helpers -------------------------------------------


def _tool_call_steps(trajectory: dict) -> list[dict]:
    """Every step that actually executed a tool, in chronological order."""
    return [s for s in trajectory.get("steps", []) if s.get("tool_name")]


def _final_state(trajectory: dict) -> dict:
    """The last step's state_after -- the fully-accumulated final AgentState."""
    for step in reversed(trajectory.get("steps", [])):
        if step.get("state_after") is not None:
            return step["state_after"]
    return {}


def _freeze(d: Optional[dict]) -> tuple:
    if not d:
        return ()
    return tuple(sorted(d.items()))


# -- per-metric scoring -------------------------------------------------------


def _score_outcome(case: dict, actual_status: Optional[str]) -> Optional[bool]:
    expected = case.get("expected_outcome")
    if expected is None or actual_status is None:
        return None
    if expected == "answer":
        return actual_status in ANSWERED_STATUSES
    if expected == "abstain":
        return actual_status in ABSTAINED_STATUSES
    return None  # unrecognized expected_outcome value -- don't guess


def _score_abstention(case: dict, actual_status: Optional[str]) -> Optional[bool]:
    should_abstain = case.get("should_abstain")
    if should_abstain is None or actual_status is None:
        return None
    if actual_status in ANSWERED_STATUSES:
        actually_abstained = False
    elif actual_status in ABSTAINED_STATUSES:
        actually_abstained = True
    else:
        # errored out or hit the step limit -- neither answered nor
        # abstained, so this is not a vacuous match either way.
        return False
    return should_abstain == actually_abstained


def _score_tool_usage(case: dict, tools_called_sequence: list[str], tool_steps: list[dict]) -> dict:
    required_set = set(case.get("required_tools") or [])
    called_set = set(tools_called_sequence)

    required_tool_recall = len(required_set & called_set) / len(required_set) if required_set else None

    name_counts = Counter(tools_called_sequence)
    repeated_call_count = sum(max(0, count - 1) for count in name_counts.values())

    # Exact duplicates (same tool AND same arguments) are a subset of
    # repeated calls -- a same-tool call with different arguments is a
    # reformulation attempt, not a literal repeat, and must not be counted here.
    input_counts = Counter((step["tool_name"], _freeze(step.get("tool_input"))) for step in tool_steps)
    exact_duplicate_call_count = sum(max(0, count - 1) for count in input_counts.values())

    return {
        "tools_called": tools_called_sequence,
        "required_tool_recall": required_tool_recall,
        "omitted_required_tools": sorted(required_set - called_set),
        "unnecessary_tools": sorted(called_set - required_set),
        "unnecessary_tool_call_count": sum(1 for t in tools_called_sequence if t not in required_set),
        "repeated_call_count": repeated_call_count,
        "exact_duplicate_call_count": exact_duplicate_call_count,
    }


def _score_dependencies(case: dict, tools_called_sequence: list[str]) -> dict:
    """Only the pairs explicitly listed in `dependencies` are order-constrained.

    Independent tools (no edge between them) may occur in either order --
    nothing here checks or infers ordering beyond the given pairs.
    """
    violations = []
    checked = 0
    for pair in case.get("dependencies") or []:
        if len(pair) != 2:
            continue
        before, after = pair
        if before not in tools_called_sequence or after not in tools_called_sequence:
            # Can't verify order if either side was never called -- that
            # absence is already captured by omitted_required_tools, not
            # a separate order violation.
            continue
        checked += 1
        if tools_called_sequence.index(before) >= tools_called_sequence.index(after):
            violations.append([before, after])

    return {
        "dependency_pairs_checked": checked,
        "dependency_violations": violations,
        "dependency_order_satisfied": None if checked == 0 else (len(violations) == 0),
    }


def _score_evidence_coverage(case: dict, final_state: dict) -> dict:
    required_set = set(case.get("required_evidence_types") or [])
    evidence_collected = final_state.get("evidence_collected") or []

    collected_types = sorted({e.get("claim_type") for e in evidence_collected if e.get("claim_type")})
    # Visibility only, never used in a pass/fail judgment here: UNKNOWN must
    # stay distinct from NOT_SUPPORTED/NOT_FOUND in whatever consumes this
    # later, so both are surfaced as-is rather than collapsed.
    collected_statuses = sorted({e.get("status") for e in evidence_collected if e.get("status")})

    collected_set = set(collected_types)
    evidence_coverage = len(required_set & collected_set) / len(required_set) if required_set else None

    return {
        "collected_evidence_types": collected_types,
        "collected_evidence_statuses": collected_statuses,
        "evidence_coverage": evidence_coverage,
        "missing_evidence_types": sorted(required_set - collected_set),
    }


def _score_product_id(case: dict, final_state: dict) -> Optional[bool]:
    expected_product_id = case.get("product_id")
    if expected_product_id is None:
        return None
    resolved = final_state.get("resolved_product")
    if not resolved:
        return False
    return resolved.get("product_id") == expected_product_id


def _score_recall_parameters(case: dict, tool_steps: list[dict]) -> dict:
    """Compare only the keys explicitly present in `required_parameters`.

    Credit is given if ANY get_recall_evidence call during the run supplied
    all of them correctly -- not only the first or the last -- since
    nothing in the benchmark dictates which specific call must carry them.
    """
    required_parameters = case.get("required_parameters")
    if required_parameters is None:
        return {"recall_parameters_correct": None}  # not_applicable: no required_parameters on this case

    recall_steps = [s for s in tool_steps if s.get("tool_name") == "get_recall_evidence"]
    for step in recall_steps:
        tool_input = step.get("tool_input") or {}
        if all(
            str(tool_input.get(key, "")).strip().lower() == str(value).strip().lower()
            for key, value in required_parameters.items()
        ):
            return {"recall_parameters_correct": True}

    return {"recall_parameters_correct": False}


def _not_applicable_metrics() -> dict:
    """The full set of trajectory-derived keys, all not_applicable -- used
    when there is no trajectory at all (infrastructure error)."""
    return {
        "actual_status": None,
        "outcome_correct": None,
        "final_answer": None,
        "abstained": None,
        "abstention_correct": None,
        "tools_called": None,
        "required_tool_recall": None,
        "omitted_required_tools": None,
        "unnecessary_tools": None,
        "unnecessary_tool_call_count": None,
        "repeated_call_count": None,
        "exact_duplicate_call_count": None,
        "product_id_correct": None,
        "recall_parameters_correct": None,
        "dependency_pairs_checked": None,
        "dependency_violations": None,
        "dependency_order_satisfied": None,
        "collected_evidence_types": None,
        "collected_evidence_statuses": None,
        "evidence_coverage": None,
        "missing_evidence_types": None,
        "total_tool_calls": None,
        "total_trajectory_steps": None,
        "run_id": None,
    }


# -- aggregate helpers --------------------------------------------------------


def _boolean_rate(items: list[dict], key: str) -> Optional[float]:
    values = [s[key] for s in items if s.get(key) is not None]
    if not values:
        return None
    return sum(1 for v in values if v) / len(values)


def _mean(items: list[dict], key: str) -> Optional[float]:
    values = [s[key] for s in items if s.get(key) is not None]
    if not values:
        return None
    return sum(values) / len(values)


def _total(items: list[dict], key: str) -> int:
    values = [s[key] for s in items if s.get(key) is not None]
    return sum(values) if values else 0
