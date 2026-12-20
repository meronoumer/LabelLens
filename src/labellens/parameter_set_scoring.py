"""parameter_set_correct: an Experiment-3-only metric, additional to and
independent of scoring.py's recall_parameters_correct.

recall_parameters_correct (scoring.py, UNCHANGED by this module) answers:
    "Did the Actor include all required parameters, with correct values,
    in some get_recall_evidence call?"
It never penalizes extra parameters.

parameter_set_correct answers the complementary question Experiment 3
needs:
    "Did the Actor use the appropriate parameter set for the question
    asked -- neither omitting a required parameter nor adding one that
    was pre-declared inappropriate for this case?"

Specification (decided before implementation, not inferred post-hoc):

- A case opts into this metric by declaring `required_parameters`
  and/or `forbidden_parameters`. `required_parameters` is the same
  dict-of-literal-values field scoring.py already reads.
  `forbidden_parameters` is a NEW field: a list of parameter *names*
  (not values) that must not appear, with a non-null value, in the
  same call. If a case declares neither field, this metric is
  not_applicable (None) for it -- existing v1/v2 cases are unaffected.

- Open-world, not closed-world: a parameter name that is neither in
  `required_parameters` nor in `forbidden_parameters` has NO effect on
  this metric, in either direction. The benchmark must pre-declare
  what's inappropriate for a given case; this function never infers
  "extra = bad" on its own. A case with required_parameters but no
  forbidden_parameters degenerates to exactly recall_parameters_correct's
  verdict -- this metric only diverges from it where a case explicitly
  says it should.

  `allowed_parameters` may also be declared on a case, purely for human
  readability (so a reader can tell "this was deliberately tolerated"
  from "this was simply never considered"). This function does not read
  it -- under the open-world rule above, anything not forbidden is
  already tolerated, so an allow-list has no separate scoring effect.

- Multiple get_recall_evidence calls: mirrors recall_parameters_correct's
  own "any call in the run" convention exactly, for consistency. The
  metric is True if *at least one* call in the trajectory has every
  required parameter present and correct AND none of the forbidden
  parameters present. An early flawed call followed by a later clean
  one scores True -- this metric asks only "was an appropriate call
  ever made," not "how many attempts did it take" (that is already a
  separate, existing dimension: repeated_call_count/unnecessary_tool_call_count).

- A forbidden parameter counts as "present" only if its value is not
  None, matching how ReActOrchestrator._map_arguments already strips null
  optional arguments before they reach the real tool call -- a key
  present with a null value is not a call-time argument.
"""

from __future__ import annotations

from typing import Optional


def score_parameter_set(case: dict, trajectory: dict, *, infrastructure_error: Optional[str] = None) -> dict:
    """Score one case's parameter-set appropriateness.

    Takes the same (case, trajectory) shape as scoring.score_case, and
    the same infrastructure_error convention, so it can be called
    alongside it without depending on any of its (or any other) private
    internals.
    """
    required = case.get("required_parameters")
    forbidden = case.get("forbidden_parameters")

    if required is None and forbidden is None:
        return {"parameter_set_correct": None}  # this case didn't opt into the metric

    if infrastructure_error is not None:
        return {"parameter_set_correct": None}  # no trajectory was ever produced

    required = required or {}
    forbidden = forbidden or []

    recall_steps = [
        step for step in trajectory.get("steps", []) if step.get("tool_name") == "get_recall_evidence"
    ]

    for step in recall_steps:
        tool_input = step.get("tool_input") or {}

        required_satisfied = all(
            str(tool_input.get(key, "")).strip().lower() == str(value).strip().lower()
            for key, value in required.items()
        )
        no_forbidden_present = not any(tool_input.get(key) is not None for key in forbidden)

        if required_satisfied and no_forbidden_present:
            return {"parameter_set_correct": True}

    return {"parameter_set_correct": False}
