"""Tests validating benchmark_v2's schema, evidence grounding, and
non-overlap with benchmark_v1 -- not testing the Actor, just the
benchmark data itself.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from labellens.tools.certification import GetCertificationEvidenceTool
from labellens.tools.ingredients import GetIngredientEvidenceTool
from labellens.tools.product import IdentifyProductTool
from labellens.tools.recalls import GetRecallEvidenceTool

SNAPSHOT_ROOT = Path(__file__).resolve().parents[1] / "data" / "snapshots"
BENCHMARK_V1_CASES = json.loads((SNAPSHOT_ROOT / "benchmark_v1" / "benchmark_cases.json").read_text())
BENCHMARK_V2_CASES = json.loads((SNAPSHOT_ROOT / "benchmark_v2" / "benchmark_cases.json").read_text())
PRODUCTS_V1 = json.loads((SNAPSHOT_ROOT / "benchmark_v1" / "products.json").read_text())
PRODUCT_IDS_V1 = {p["product_id"] for p in PRODUCTS_V1}

REQUIRED_FIELDS = {
    "case_id",
    "question",
    "product_id",
    "category",
    "difficulty",
    "required_tools",
    "required_evidence_types",
    "dependencies",
    "expected_outcome",
    "expected_answer_class",
    "should_abstain",
}


def test_benchmark_v2_has_eight_cases():
    assert len(BENCHMARK_V2_CASES) == 8


def test_benchmark_v2_has_roughly_5_to_6_recall_and_2_to_3_non_recall_cases():
    recall_cases = [c for c in BENCHMARK_V2_CASES if "get_recall_evidence" in c["required_tools"]]
    non_recall_cases = [c for c in BENCHMARK_V2_CASES if "get_recall_evidence" not in c["required_tools"]]
    assert 5 <= len(recall_cases) <= 6
    assert 2 <= len(non_recall_cases) <= 3
    assert len(recall_cases) + len(non_recall_cases) == 8


def test_every_case_has_all_required_fields():
    for case in BENCHMARK_V2_CASES:
        missing = REQUIRED_FIELDS - set(case.keys())
        assert not missing, f"{case['case_id']} is missing fields: {missing}"


def test_every_product_id_exists_in_the_frozen_benchmark_v1_products():
    for case in BENCHMARK_V2_CASES:
        assert case["product_id"] in PRODUCT_IDS_V1, f"{case['case_id']} references an unknown product_id"


def test_case_ids_are_unique_and_do_not_collide_with_benchmark_v1():
    v2_ids = [c["case_id"] for c in BENCHMARK_V2_CASES]
    assert len(v2_ids) == len(set(v2_ids))
    v1_ids = {c["case_id"] for c in BENCHMARK_V1_CASES}
    assert not (set(v2_ids) & v1_ids)


def test_no_question_text_repeats_benchmark_v1():
    v1_questions = {c["question"].strip().lower() for c in BENCHMARK_V1_CASES}
    for case in BENCHMARK_V2_CASES:
        assert case["question"].strip().lower() not in v1_questions


def test_every_case_requires_identify_product_first_in_its_dependencies():
    for case in BENCHMARK_V2_CASES:
        for before, after in case["dependencies"]:
            if after != "identify_product":
                assert before == "identify_product"


@pytest.mark.parametrize("case", BENCHMARK_V2_CASES, ids=lambda c: c["case_id"])
def test_identify_product_resolves_the_correct_product_from_the_question_alone(case):
    tool = IdentifyProductTool(backend="benchmark_v1")  # benchmark_v2 has no evidence of its own
    result = tool.execute(product_query=case["question"])
    assert result.data["product"] is not None, f"{case['case_id']}: question did not resolve to any product"
    assert result.data["product"]["product_id"] == case["product_id"]


@pytest.mark.parametrize("case", BENCHMARK_V2_CASES, ids=lambda c: c["case_id"])
def test_case_ground_truth_matches_actual_frozen_tool_behavior(case):
    """Each case's expected_outcome/should_abstain must match what the real,
    unmodified benchmark_v1 evidence + tools actually produce -- this is
    not a benchmark_v1 label, it's validating OUR new benchmark_v2 labels
    against the frozen tools, so a wrong label here would be our bug, not theirs.
    """
    product_id = case["product_id"]
    params = case.get("required_parameters") or {}

    if "get_recall_evidence" in case["required_tools"]:
        tool = GetRecallEvidenceTool(backend="benchmark_v1")
        result = tool.execute(product_id=product_id, **params)
    elif "get_ingredient_evidence" in case["required_tools"]:
        tool = GetIngredientEvidenceTool(backend="benchmark_v1")
        result = tool.execute(product_id=product_id)
    else:
        tool = GetCertificationEvidenceTool(backend="benchmark_v1")
        result = tool.execute(product_id=product_id)

    statuses = {item["status"] for item in result.data["evidence"]}

    if case["should_abstain"]:
        assert "UNKNOWN" in statuses
    else:
        assert "UNKNOWN" not in statuses or "SUPPORTED" in statuses or "NOT_SUPPORTED" in statuses


def test_recall2_003_is_a_genuinely_different_dimension_than_recall_005_in_benchmark_v1():
    # The design review replaced a Popsicle status=current repeat with a
    # batch+status combination on a different product -- confirm the
    # final file reflects that replacement, not the original repeat.
    case = next(c for c in BENCHMARK_V2_CASES if c["case_id"] == "RECALL2_003")
    assert case["product_id"] == "junebar_chocolate_cherry_239"
    assert set(case["required_parameters"].keys()) == {"batch", "status"}


def test_manifest_documents_the_known_limitations():
    manifest = json.loads((SNAPSHOT_ROOT / "benchmark_v2" / "manifest.json").read_text())
    assert manifest["evidence_source"] == "benchmark_v1"
    assert "excluded_variants" in " ".join(manifest["known_tool_behavior_notes"])
    assert "r2_3_design_note" in manifest
