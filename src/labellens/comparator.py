"""The Comparator: compares baseline trajectories and produces general
tool-use guidance, per the AvaTaR-inspired avatar_v1 experiment design.

Four separable steps, deliberately kept separate so each can be tested
and audited independently:

1. `build_comparator_input()` -- pure data curation from already-saved
   baseline_v1 trajectories/results. No model call. Anonymizes product
   identity (`[PRODUCT]` for free text, `PRODUCT_ID` for the literal
   product_id argument value) while preserving every scoping-parameter
   detail (batch/lot/upc/package_type/status values stay real -- those
   are exactly what's under comparison).
2. `call_comparator_model()` -- the one function that actually calls the
   OpenAI API. Never invoked by any test or by building the input; it's
   the one deliberate stop-point before a live call.
3. `extract_and_validate_guidance()` -- the *only* sanctioned path from
   raw output to accepted guidance: extract verbatim, then check it
   against `build_forbidden_terms()`'s list (real case_ids, product
   names/brands/aliases, and literal required_parameter values). Any
   violation raises `GuidanceValidationError` -- there is no hand-edit
   parameter anywhere in this path. A failure means stop and reconsider
   the Comparator call, not patch the text.
4. `build_optimized_instructions()` -- appends accepted (i.e. already
   validated) guidance text to the frozen SYSTEM_INSTRUCTIONS. Never
   rewrites the original.

Nothing here tells the Comparator what the known problem is -- the
prompt asks it to compare two already-labeled groups (recall_parameters_correct
true/false) and describe the general difference, without naming
"package_type" or "parameter specificity" anywhere.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Optional

PRODUCT_PLACEHOLDER = "[PRODUCT]"
PRODUCT_ID_PLACEHOLDER = "PRODUCT_ID"

COMPARATOR_INSTRUCTIONS = (
    "You are reviewing six anonymized tool-use trajectories from an AI agent that answers "
    "questions about packaged food products using external tools (identify_product, "
    "get_ingredient_evidence, get_certification_evidence, get_recall_evidence). The specific "
    "product in each trajectory has been replaced with [PRODUCT] or PRODUCT_ID; everything "
    "else is unchanged.\n\n"
    "For each trajectory you are given: the question asked, the ordered sequence of tool calls "
    "the agent made with the exact arguments it supplied, the full set of parameters that were "
    "actually relevant to answering that question correctly, and whether the agent's tool call "
    "ultimately supplied all of the relevant parameters correctly (true or false).\n\n"
    "Compare the trajectories marked true against the trajectories marked false. Identify the "
    "general difference in tool-use behavior between the two groups -- not anything specific to "
    "these six questions, but a pattern that would generalize to other questions and other tools.\n\n"
    "Then state that general difference as a short, actionable piece of guidance for the agent's "
    "future behavior. The guidance must:\n"
    "- contain no product names,\n"
    "- contain no case or trajectory identifiers,\n"
    "- contain no literal parameter values (no UPCs, lot numbers, batch codes, package descriptions, "
    "or similar),\n"
    "- describe a general principle about how to use tools, not a rule specific to any single "
    "question, product, or tool.\n\n"
    "Respond with exactly two sections, in this order:\n"
    "Observed pattern: <your analysis of what differs between the two groups>\n"
    "General guidance: <the resulting instruction, 1-3 sentences, suitable for appending to an "
    "AI agent's existing system instructions>"
)


def anonymize_text(text: str, product_record: dict) -> str:
    """Replace the first (longest-matching) occurrence of this product's
    name/brand/alias in `text` with PRODUCT_PLACEHOLDER, case-insensitively.

    Tries candidates longest-first so e.g. "Popsicle Jolly Rancher" is
    matched and replaced whole, rather than a shorter substring like
    "Popsicle" alone matching first and leaving "Jolly Rancher" exposed.
    """
    candidates = [product_record.get("name"), product_record.get("brand"), *product_record.get("aliases", [])]
    candidates = sorted({c for c in candidates if c}, key=len, reverse=True)

    for candidate in candidates:
        match = re.search(re.escape(candidate), text, flags=re.IGNORECASE)
        if match:
            return text[: match.start()] + PRODUCT_PLACEHOLDER + text[match.end() :]
    return text


def _anonymize_arguments(tool_name: str, arguments: dict) -> dict:
    """Replace a literal product_id value with a fixed placeholder.

    Scoping-parameter values (upc/lot/batch/package_type/status) and the
    `answer`/`reason` arguments of finish/abstain are left untouched --
    those are exactly what the comparison is about. `query`/`product_id`
    identity values are handled by the caller via `anonymize_text` for
    free-text fields; `product_id` itself is a literal snake_case
    identifier, not natural language, so it's replaced wholesale here.
    """
    anonymized = dict(arguments)
    if "product_id" in anonymized:
        anonymized["product_id"] = PRODUCT_ID_PLACEHOLDER
    return anonymized


def _tool_call_observations(trajectory: dict) -> list[dict]:
    """The final step's accumulated observations list -- already in
    Actor-facing argument vocabulary (e.g. "query", not "product_query"),
    thanks to react_orchestrator.py's existing observation-arguments visibility
    fix. Using this instead of each step's raw tool_input avoids having to
    re-derive the Actor-facing key names by hand.
    """
    for step in reversed(trajectory.get("steps", [])):
        state_after = step.get("state_after")
        if state_after is not None:
            return state_after.get("observations") or []
    return []


def build_trajectory_entry(label: str, case: dict, trajectory: dict, score_row: dict, product_record: dict) -> dict:
    """Curate one trajectory into the anonymized shape the Comparator sees.

    Deliberately excludes: raw evidence payloads, URLs, tool_output
    content, state snapshots -- anything beyond the question, the tool
    calls actually made, the ground-truth required parameters, and the
    scorer's verdict.
    """
    anonymized_question = anonymize_text(case["question"], product_record)

    ordered_tool_calls = []
    for observation in _tool_call_observations(trajectory):
        tool_name = observation.get("tool_name")
        if tool_name is None:
            continue
        arguments = dict(observation.get("arguments") or {})
        if "query" in arguments and isinstance(arguments["query"], str):
            arguments["query"] = anonymize_text(arguments["query"], product_record)
        arguments = _anonymize_arguments(tool_name, arguments)
        ordered_tool_calls.append({"tool": tool_name, "arguments": arguments})

    return {
        "label": label,
        "anonymized_question": anonymized_question,
        "ordered_tool_calls": ordered_tool_calls,
        "required_parameters": case.get("required_parameters") or {},
        "recall_parameters_correct": score_row.get("recall_parameters_correct"),
    }


def build_comparator_input(
    case_ids: list[str],
    cases_by_id: dict[str, dict],
    trajectories_by_id: dict[str, dict],
    scores_by_id: dict[str, dict],
    products_by_id: dict[str, dict],
) -> tuple[dict, dict]:
    """Build (comparator_input_payload, audit_mapping).

    `comparator_input_payload` is exactly what would be sent to the model
    -- no real case_id or product_id anywhere in it. `audit_mapping` is
    for our own records only (label -> real case_id/product_id) and must
    never be passed to the model.
    """
    labels = [f"Trajectory {chr(ord('A') + i)}" for i in range(len(case_ids))]

    trajectories = []
    mapping = {}
    for label, case_id in zip(labels, case_ids):
        case = cases_by_id[case_id]
        trajectory = trajectories_by_id[case_id]
        score_row = scores_by_id[case_id]
        product_record = products_by_id[case["product_id"]]

        trajectories.append(build_trajectory_entry(label, case, trajectory, score_row, product_record))
        mapping[label] = {"case_id": case_id, "product_id": case["product_id"]}

    payload = {
        "task": (
            "Six anonymized tool-use trajectories for comparison. Each shows a question, the "
            "ordered tool calls made, the parameters that were actually required to answer "
            "correctly, and whether the agent's tool call supplied them correctly."
        ),
        "trajectories": trajectories,
    }
    return payload, mapping


def load_baseline_recall_materials(
    baseline_dir: Path, case_ids: list[str]
) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
    """Load the real, already-saved baseline_v1 cases/trajectories/scores
    for the given case_ids, keyed by case_id. Reads benchmark_cases.json,
    trajectories/<case_id>.json, and results.jsonl -- none of it modified.
    """
    from labellens.run_baseline import DEFAULT_SNAPSHOT_ROOT

    all_cases = json.loads((DEFAULT_SNAPSHOT_ROOT / "benchmark_v1" / "benchmark_cases.json").read_text())
    cases_by_id = {c["case_id"]: c for c in all_cases if c["case_id"] in case_ids}

    trajectories_by_id = {}
    for case_id in case_ids:
        path = baseline_dir / "trajectories" / f"{case_id}.json"
        trajectories_by_id[case_id] = json.loads(path.read_text())

    scores_by_id = {}
    with (baseline_dir / "results.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["case_id"] in case_ids:
                scores_by_id[row["case_id"]] = row

    return cases_by_id, trajectories_by_id, scores_by_id


def load_products(snapshot_dir: Path) -> dict[str, dict]:
    products = json.loads((snapshot_dir / "products.json").read_text())
    return {p["product_id"]: p for p in products}


# -- the one function that makes a live call; never invoked by tests --------


def call_comparator_model(payload: dict, *, model: str, client: Optional[object] = None) -> str:
    """Call the OpenAI Responses API with the Comparator's instructions and
    the curated input payload. Returns the raw, unparsed output text.

    Free-text output, not the structured AgentDecision schema -- the
    Comparator is answering an analysis question, not choosing an action.
    Requires OPENAI_API_KEY; never called by any test in this codebase.
    """
    if client is None:
        from openai import OpenAI

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("call_comparator_model requires the OPENAI_API_KEY environment variable to be set.")
        client = OpenAI(api_key=api_key)

    response = client.responses.create(
        model=model,
        instructions=COMPARATOR_INSTRUCTIONS,
        input=json.dumps(payload),
    )
    return response.output_text


# -- turning accepted guidance into the optimized instructions file ---------


class GuidanceValidationError(Exception):
    """Raised when the Comparator's extracted guidance violates a leakage or
    format rule. There is no repair path for this -- the caller must stop,
    not rewrite the text by hand. The right response is to reconsider the
    Comparator prompt/input and re-run the call, never to hand-edit the output.
    """


def extract_guidance_section(raw_output: str) -> str:
    """Pull the "General guidance" section out of the Comparator's raw,
    two-section response, verbatim. A parser only -- it does not judge or
    modify the text. Validation (and the decision to stop rather than
    fix anything) happens separately, in `validate_guidance`.
    """
    match = re.search(r"General guidance:\s*(.+)", raw_output, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        raise ValueError("Could not find a 'General guidance:' section in the Comparator's output.")
    return match.group(1).strip()


def build_forbidden_terms(
    mapping: dict, cases_by_id: dict[str, dict], products_by_id: dict[str, dict]
) -> list[str]:
    """Derive the exact list of terms that must not appear in accepted
    guidance, from the real data the Comparator was actually shown --
    not a hand-maintained list that could drift out of sync.

    Includes: every real case_id in the audit mapping, every real
    product_id/name/brand/alias for the products those cases reference,
    and every literal required_parameter value across those cases (UPCs,
    lot/batch codes, package descriptions, status values).
    """
    terms: set[str] = set()

    for entry in mapping.values():
        case_id = entry["case_id"]
        product_id = entry["product_id"]
        terms.add(case_id)
        terms.add(product_id)

        product = products_by_id.get(product_id)
        if product:
            for field in ("name", "brand"):
                if product.get(field):
                    terms.add(product[field])
            terms.update(product.get("aliases", []))

        case = cases_by_id.get(case_id)
        if case:
            for value in (case.get("required_parameters") or {}).values():
                terms.add(str(value))

    return sorted(t for t in terms if t)


def validate_guidance(guidance: str, forbidden_terms: list[str]) -> list[str]:
    """Return every forbidden term that appears (case-insensitively) in
    `guidance`. Empty list means the guidance is clean. Pure, no side effects.
    """
    guidance_lower = guidance.lower()
    return [term for term in forbidden_terms if term.lower() in guidance_lower]


def extract_and_validate_guidance(raw_output: str, forbidden_terms: list[str]) -> str:
    """The one sanctioned path from raw Comparator output to accepted
    guidance: extract verbatim, validate against the forbidden-term list,
    and either return it unmodified or raise. There is deliberately no
    parameter here for a hand-edited replacement string -- if the
    extracted text fails validation, the only options are to stop (raise)
    or to go back and re-run the Comparator call itself.
    """
    guidance = extract_guidance_section(raw_output)
    violations = validate_guidance(guidance, forbidden_terms)
    if violations:
        raise GuidanceValidationError(
            f"Extracted guidance violates the leakage/format rules -- found forbidden term(s) "
            f"{violations!r} in: {guidance!r}. Stopping rather than rewriting; re-run the "
            f"Comparator call if you want a different result."
        )
    return guidance


def build_optimized_instructions(base_instructions: str, accepted_guidance: str) -> str:
    """Append accepted guidance to the frozen baseline instructions.

    Appends only -- never rewrites or reorders the original text, so the
    causal change between baseline and optimized instructions stays a
    small, legible diff.
    """
    return base_instructions.rstrip() + " " + accepted_guidance.strip()
