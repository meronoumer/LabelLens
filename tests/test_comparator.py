"""Tests for the Comparator module (src/labellens/comparator.py).

`call_comparator_model` is tested with an injected fake client only --
never a real `openai.OpenAI` instance, never a network call, no API key
required anywhere in this file.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from labellens.comparator import (
    PRODUCT_ID_PLACEHOLDER,
    PRODUCT_PLACEHOLDER,
    GuidanceValidationError,
    anonymize_text,
    build_comparator_input,
    build_forbidden_terms,
    build_optimized_instructions,
    build_trajectory_entry,
    call_comparator_model,
    extract_and_validate_guidance,
    extract_guidance_section,
    load_baseline_recall_materials,
    load_products,
    validate_guidance,
)
from labellens.run_baseline import DEFAULT_SNAPSHOT_ROOT

POPSICLE_PRODUCT = {
    "product_id": "popsicle_jolly_rancher_single_271",
    "brand": "Popsicle",
    "name": "Jolly Rancher Frozen Confection Pop",
    "aliases": ["Popsicle Jolly Rancher", "Jolly Rancher Popsicle", "Jolly Rancher Frozen Pop"],
}


# -- anonymization -------------------------------------------------------------


def test_anonymize_text_replaces_the_longest_matching_alias():
    text = "Was this single-serve Popsicle Jolly Rancher product recalled for milk?"
    result = anonymize_text(text, POPSICLE_PRODUCT)
    assert result == f"Was this single-serve {PRODUCT_PLACEHOLDER} product recalled for milk?"
    assert "Popsicle" not in result
    assert "Jolly Rancher" not in result


def test_anonymize_text_preserves_everything_else_including_numbers():
    text = "Was the 18-count Popsicle Jolly Rancher multipack included in that recall?"
    result = anonymize_text(text, POPSICLE_PRODUCT)
    assert result == f"Was the 18-count {PRODUCT_PLACEHOLDER} multipack included in that recall?"
    assert "18-count" in result  # non-identity detail preserved


def test_anonymize_text_is_a_no_op_when_no_candidate_matches():
    text = "This text mentions no product at all."
    assert anonymize_text(text, POPSICLE_PRODUCT) == text


# -- curated trajectory entry ---------------------------------------------------


def test_build_trajectory_entry_anonymizes_question_and_product_id_but_keeps_parameter_values():
    case = {
        "question": "Was the 18-count Popsicle Jolly Rancher multipack included in that recall?",
        "required_parameters": {"package_type": "18-count retail multipack"},
    }
    trajectory = {
        "steps": [
            {
                "tool_name": None,
                "state_after": {
                    "observations": [
                        {"tool_name": "identify_product", "arguments": {"query": "18-count Popsicle Jolly Rancher multipack"}},
                        {
                            "tool_name": "get_recall_evidence",
                            "arguments": {
                                "product_id": "popsicle_jolly_rancher_single_271",
                                "package_type": "18-count multipack",
                            },
                        },
                    ]
                },
            }
        ]
    }
    score_row = {"recall_parameters_correct": False}

    entry = build_trajectory_entry("Trajectory B", case, trajectory, score_row, POPSICLE_PRODUCT)

    assert entry["label"] == "Trajectory B"
    assert PRODUCT_PLACEHOLDER in entry["anonymized_question"]
    assert "Popsicle" not in entry["anonymized_question"]

    identify_call, recall_call = entry["ordered_tool_calls"]
    assert identify_call["arguments"]["query"] == f"18-count {PRODUCT_PLACEHOLDER} multipack"
    assert recall_call["arguments"]["product_id"] == PRODUCT_ID_PLACEHOLDER
    assert recall_call["arguments"]["package_type"] == "18-count multipack"  # real value preserved

    assert entry["required_parameters"] == {"package_type": "18-count retail multipack"}  # real value preserved
    assert entry["recall_parameters_correct"] is False


# -- building the full input from real baseline_v1 data ------------------------


RECALL_CASE_IDS = ["RECALL_001", "RECALL_002", "RECALL_003", "RECALL_004", "RECALL_005", "RECALL_006"]
BASELINE_DIR = Path(__file__).resolve().parents[1] / "data" / "experiments" / "baseline_v1"


@pytest.mark.skipif(not BASELINE_DIR.exists(), reason="baseline_v1 results not present in this checkout")
def test_build_comparator_input_from_real_baseline_v1_has_no_product_name_leakage():
    cases_by_id, trajectories_by_id, scores_by_id = load_baseline_recall_materials(BASELINE_DIR, RECALL_CASE_IDS)
    products_by_id = load_products(DEFAULT_SNAPSHOT_ROOT / "benchmark_v1")

    payload, mapping = build_comparator_input(
        RECALL_CASE_IDS, cases_by_id, trajectories_by_id, scores_by_id, products_by_id
    )

    assert len(payload["trajectories"]) == 6
    assert [t["label"] for t in payload["trajectories"]] == [f"Trajectory {c}" for c in "ABCDEF"]

    import json

    payload_text = json.dumps(payload)
    forbidden_strings = [
        "Popsicle",
        "Jolly Rancher",
        "Junebar",
        "Chocolate Cherry",
        "Zingerman",
        "Eridanous",
        "popsicle_jolly_rancher",
        "junebar_chocolate_cherry",
        "zingermans_pb_crush",
        "eridanous_shortbread",
    ]
    for forbidden in forbidden_strings:
        assert forbidden.lower() not in payload_text.lower(), f"leaked: {forbidden}"

    # the audit mapping (never sent to the model) does have the real identities
    assert mapping["Trajectory A"]["case_id"] == "RECALL_001"
    assert mapping["Trajectory F"]["case_id"] == "RECALL_006"


@pytest.mark.skipif(not BASELINE_DIR.exists(), reason="baseline_v1 results not present in this checkout")
def test_build_comparator_input_preserves_the_known_true_false_split():
    cases_by_id, trajectories_by_id, scores_by_id = load_baseline_recall_materials(BASELINE_DIR, RECALL_CASE_IDS)
    products_by_id = load_products(DEFAULT_SNAPSHOT_ROOT / "benchmark_v1")

    payload, _ = build_comparator_input(RECALL_CASE_IDS, cases_by_id, trajectories_by_id, scores_by_id, products_by_id)

    verdicts = [t["recall_parameters_correct"] for t in payload["trajectories"]]
    assert verdicts.count(False) == 2  # RECALL_001, RECALL_002
    assert verdicts.count(True) == 4  # RECALL_003-006


# -- calling the model (fake client only, never real) ---------------------------


class FakeComparatorResponses:
    def __init__(self, output_text: str) -> None:
        self.output_text_to_return = output_text
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        from types import SimpleNamespace

        return SimpleNamespace(output_text=self.output_text_to_return)


class FakeComparatorClient:
    def __init__(self, output_text: str) -> None:
        self.responses = FakeComparatorResponses(output_text)


def test_call_comparator_model_sends_instructions_and_payload_and_returns_raw_text():
    fake_output = "Observed pattern: ...\nGeneral guidance: Always double-check details."
    fake_client = FakeComparatorClient(fake_output)
    payload = {"task": "x", "trajectories": []}

    result = call_comparator_model(payload, model="gpt-6-luna", client=fake_client)

    assert result == fake_output
    call = fake_client.responses.calls[0]
    assert call["model"] == "gpt-6-luna"
    assert "Compare the trajectories" in call["instructions"]
    assert "package_type" not in call["instructions"].lower()  # not told the answer up front


# -- extracting guidance and building optimized instructions -------------------


def test_extract_guidance_section_pulls_out_just_that_section():
    raw = "Observed pattern: successful calls pass more detail.\nGeneral guidance: Preserve specific details from the question when calling a tool."
    guidance = extract_guidance_section(raw)
    assert guidance == "Preserve specific details from the question when calling a tool."


def test_extract_guidance_section_raises_if_section_missing():
    with pytest.raises(ValueError):
        extract_guidance_section("No sections here at all.")


def test_build_optimized_instructions_appends_without_rewriting_the_original():
    base = "You are the Actor. Do X."
    guidance = "Also preserve specific details."
    optimized = build_optimized_instructions(base, guidance)

    assert optimized.startswith(base)
    assert guidance in optimized
    assert optimized != base


# -- forbidden-term list derivation, and the no-hand-edit validation gate -----


@pytest.mark.skipif(not BASELINE_DIR.exists(), reason="baseline_v1 results not present in this checkout")
def test_build_forbidden_terms_includes_real_case_ids_products_and_parameter_values():
    cases_by_id, _, _ = load_baseline_recall_materials(BASELINE_DIR, RECALL_CASE_IDS)
    products_by_id = load_products(DEFAULT_SNAPSHOT_ROOT / "benchmark_v1")
    _, mapping = build_comparator_input(
        RECALL_CASE_IDS,
        cases_by_id,
        {cid: {"steps": []} for cid in RECALL_CASE_IDS},  # trajectories irrelevant here
        {cid: {"recall_parameters_correct": True} for cid in RECALL_CASE_IDS},
        products_by_id,
    )

    terms = build_forbidden_terms(mapping, cases_by_id, products_by_id)

    assert "RECALL_001" in terms
    assert "popsicle_jolly_rancher_single_271" in terms
    assert "Popsicle Jolly Rancher" in terms  # an alias
    assert "077567003720" in terms  # a literal required_parameter value
    assert "174250" in terms


def test_validate_guidance_returns_empty_list_when_clean():
    assert validate_guidance("Preserve specific details from the question.", ["RECALL_002", "Popsicle"]) == []


def test_validate_guidance_flags_a_product_name():
    violations = validate_guidance("Always check Popsicle recalls carefully.", ["Popsicle", "RECALL_002"])
    assert violations == ["Popsicle"]


def test_validate_guidance_flags_a_literal_parameter_value():
    violations = validate_guidance("Remember lot 174250 is important.", ["174250"])
    assert violations == ["174250"]


def test_validate_guidance_is_case_insensitive():
    violations = validate_guidance("always check popsicle recalls", ["Popsicle"])
    assert violations == ["Popsicle"]


def test_extract_and_validate_guidance_returns_clean_text_unmodified():
    raw = "Observed pattern: x.\nGeneral guidance: Preserve specific identifying details when calling a tool."
    result = extract_and_validate_guidance(raw, forbidden_terms=["RECALL_002", "Popsicle", "174250"])
    assert result == "Preserve specific identifying details when calling a tool."


def test_extract_and_validate_guidance_raises_on_violation_instead_of_allowing_a_fix():
    raw = "Observed pattern: x.\nGeneral guidance: Popsicle-style questions need lot 174250 checked."
    with pytest.raises(GuidanceValidationError) as exc_info:
        extract_and_validate_guidance(raw, forbidden_terms=["Popsicle", "174250"])
    assert "Popsicle" in str(exc_info.value)
    assert "174250" in str(exc_info.value)


def test_extract_and_validate_guidance_has_no_hand_edit_parameter():
    # Confirms the function signature itself offers no way to substitute
    # a manually-rewritten string -- the only inputs are the raw output
    # and the forbidden-term list.
    import inspect

    params = list(inspect.signature(extract_and_validate_guidance).parameters)
    assert params == ["raw_output", "forbidden_terms"]
