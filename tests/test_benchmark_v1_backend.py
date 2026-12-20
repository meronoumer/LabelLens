"""Tests for the benchmark_v1 snapshot data backend.

These exercise the real snapshot files in data/snapshots/benchmark_v1/
directly (no mocking of the data itself -- it's a frozen research
fixture, same spirit as data/fixtures/products.json for unit tests).
No network access, no API key required.
"""

from __future__ import annotations

from labellens.agent.llm_client import MockLLMClient
from labellens.agent.react_actor import ReActActor
from labellens.agent.react_orchestrator import ReActOrchestrator
from labellens.agent.state import RunStatus
from labellens.tools.certification import GetCertificationEvidenceTool
from labellens.tools.ingredients import GetIngredientEvidenceTool
from labellens.tools.product import IdentifyProductTool
from labellens.tools.recalls import GetRecallEvidenceTool

CHEERIOS_ID = "cheerios_original_12oz"
SNICKERS_ID = "snickers_single_186oz"
OREO_ID = "oreo_original_family"
SAFFRON_ID = "saffronroad_chicken_tikka_10oz"
POPSICLE_ID = "popsicle_jolly_rancher_single_271"
JUNEBAR_ID = "junebar_chocolate_cherry_239"
ZINGERMANS_ID = "zingermans_pb_crush_2oz_lot174250"
ERIDANOUS_ID = "eridanous_shortbread_apricot_116"


def identify_tool() -> IdentifyProductTool:
    return IdentifyProductTool(backend="benchmark_v1")


def ingredient_tool() -> GetIngredientEvidenceTool:
    return GetIngredientEvidenceTool(backend="benchmark_v1")


def certification_tool() -> GetCertificationEvidenceTool:
    return GetCertificationEvidenceTool(backend="benchmark_v1")


def recall_tool() -> GetRecallEvidenceTool:
    return GetRecallEvidenceTool(backend="benchmark_v1")


# -- identify_product: exact id, alias, and no-hallucination -----------------


def test_cheerios_can_be_identified_by_alias():
    result = identify_tool().execute(product_query="Original Cheerios")
    assert result.success is True
    assert result.data["product"]["product_id"] == CHEERIOS_ID
    assert result.data["product"]["name"] == "Original Cheerios Heart Healthy Cereal"


def test_cheerios_can_be_identified_by_upc():
    result = identify_tool().execute(product_query="00016000487727")
    assert result.data["product"]["product_id"] == CHEERIOS_ID


def test_identify_does_not_hallucinate_a_match_for_an_unrelated_query():
    result = identify_tool().execute(product_query="Completely Unrelated Snack Brand XYZ")
    assert result.success is True
    assert result.data["product"] is None


# -- regression: reverse containment (candidate contained in query) ---------
#
# Pilot bug: natural Actor queries like "single-serve Popsicle Jolly
# Rancher product" failed because matching only checked query-in-candidate,
# never candidate-in-query, even though the stored alias "Popsicle Jolly
# Rancher" appears verbatim inside the query.


def test_exact_alias_still_resolves_popsicle():
    # sanity check: this already worked before the fix (tier 4, exact
    # alias match) -- confirms the fix didn't disturb the existing tiers.
    result = identify_tool().execute(product_query="Popsicle Jolly Rancher")
    assert result.data["product"]["product_id"] == POPSICLE_ID


def test_natural_query_with_alias_embedded_resolves_popsicle():
    result = identify_tool().execute(product_query="single-serve Popsicle Jolly Rancher product")
    assert result.data["product"]["product_id"] == POPSICLE_ID


def test_another_natural_phrasing_with_alias_embedded_resolves_popsicle():
    result = identify_tool().execute(product_query="single-serve Popsicle Jolly Rancher ice pop")
    assert result.data["product"]["product_id"] == POPSICLE_ID


def test_longer_natural_phrasing_with_alias_embedded_resolves_popsicle():
    result = identify_tool().execute(product_query="single-serve Popsicle Jolly Rancher ice pop product")
    assert result.data["product"]["product_id"] == POPSICLE_ID


def test_unrelated_text_still_does_not_resolve_after_the_fix():
    result = identify_tool().execute(
        product_query="I went grocery shopping today and bought several items for the week"
    )
    assert result.data["product"] is None


def test_reverse_containment_fixture_mode_also_resolves_a_natural_phrase():
    # requirement #3: the same general fix applies to fixture-mode matching,
    # which has no alias concept, only a reverse name check.
    result = IdentifyProductTool(backend="fixture").execute(
        product_query="is the example protein bar safe for someone with a nut allergy"
    )
    assert result.data["product"]["product_id"] == "product_001"  # "Example Protein Bar"


def test_ambiguous_reverse_containment_does_not_arbitrarily_pick_a_product():
    # Two synthetic records whose names are both verbatim substrings of
    # the same query -- neither is a stronger match than the other via
    # reverse containment, so this must return no match, not a guess.
    records = [
        {"product_id": "p1", "name": "Rancher Snack Bar", "aliases": []},
        {"product_id": "p2", "name": "Jolly Pop", "aliases": []},
    ]
    match = IdentifyProductTool._match_benchmark_record(
        "is the Rancher Snack Bar or the Jolly Pop recalled", records
    )
    assert match is None


def test_ambiguous_reverse_containment_via_aliases_does_not_arbitrarily_pick_a_product():
    records = [
        {"product_id": "p1", "name": "Alpha Product", "aliases": ["Red Bar"]},
        {"product_id": "p2", "name": "Beta Product", "aliases": ["Blue Bar"]},
    ]
    match = IdentifyProductTool._match_benchmark_record("does the Red Bar or Blue Bar contain milk", records)
    assert match is None


def test_reverse_containment_matching_the_same_product_twice_is_not_ambiguous():
    # Matching both the name AND an alias of the SAME product is one
    # distinct match, not two -- must still resolve, not be treated as
    # ambiguous.
    records = [
        {"product_id": "p1", "name": "Jolly Rancher Frozen Confection Pop", "aliases": ["Popsicle Jolly Rancher"]},
    ]
    match = IdentifyProductTool._match_benchmark_record(
        "the Jolly Rancher Frozen Confection Pop, also called Popsicle Jolly Rancher, was recalled", records
    )
    assert match is not None
    assert match["product_id"] == "p1"


# -- requirement #12: Cheerios identified + certification retrieved ----------


def test_cheerios_identified_and_certification_evidence_retrieved():
    product = identify_tool().execute(product_query="Cheerios").data["product"]
    assert product is not None

    result = certification_tool().execute(product_id=product["product_id"])
    evidence = result.data["evidence"]
    assert len(evidence) == 1
    assert evidence[0]["status"] == "SUPPORTED"
    assert evidence[0]["raw_data"]["certification_type"] == "kosher"
    assert evidence[0]["source_name"] == "OU Kosher"


# -- requirement #12: SNICKERS milk evidence ----------------------------------


def test_snickers_milk_evidence_can_be_retrieved():
    result = ingredient_tool().execute(product_id=SNICKERS_ID)
    evidence = result.data["evidence"]
    assert len(evidence) == 1
    assert evidence[0]["status"] == "SUPPORTED"
    assert "milk" in evidence[0]["value"].lower()
    assert "milk" in evidence[0]["raw_data"]["allergen_statement"]["contains"]


# -- requirement #12: SNICKERS halal returns UNKNOWN, never a false negative -


def test_snickers_halal_returns_unknown_not_false():
    result = certification_tool().execute(product_id=SNICKERS_ID)
    evidence = result.data["evidence"]
    assert len(evidence) == 1
    assert evidence[0]["status"] == "UNKNOWN"
    assert evidence[0]["status"] != "NOT_SUPPORTED"
    assert "not" not in evidence[0]["value"].split(".")[0].lower()  # first sentence makes no negative claim


def test_oreo_kosher_is_also_unknown_not_a_fabricated_negative():
    # Manufacturer describes the product as kosher, but the benchmark
    # intentionally leaves authoritative status unresolved -- must stay UNKNOWN.
    result = certification_tool().execute(product_id=OREO_ID)
    evidence = result.data["evidence"]
    assert evidence[0]["status"] == "UNKNOWN"


# -- requirement #12: Saffron Road returns both halal cert + milk evidence ---


def test_saffron_road_returns_both_halal_certification_and_milk_evidence():
    cert_result = certification_tool().execute(product_id=SAFFRON_ID)
    ing_result = ingredient_tool().execute(product_id=SAFFRON_ID)

    cert_evidence = cert_result.data["evidence"]
    assert len(cert_evidence) == 1
    assert cert_evidence[0]["status"] == "SUPPORTED"
    assert cert_evidence[0]["raw_data"]["certification_type"] == "halal"

    ing_evidence = ing_result.data["evidence"]
    assert len(ing_evidence) == 1
    assert ing_evidence[0]["status"] == "SUPPORTED"
    assert "milk" in ing_evidence[0]["raw_data"]["allergen_statement"]["contains"]


# -- requirement #12: Popsicle recall respects package/UPC details -----------


def test_popsicle_recall_matches_the_correct_single_serve_package():
    result = recall_tool().execute(
        product_id=POPSICLE_ID, upc="077567003720", package_type="single-serve 2.71 fl oz"
    )
    evidence = result.data["evidence"]
    assert len(evidence) == 1
    assert evidence[0]["status"] == "SUPPORTED"


def test_popsicle_recall_excludes_the_18_count_multipack():
    result = recall_tool().execute(product_id=POPSICLE_ID, package_type="18-count retail multipack")
    evidence = result.data["evidence"]
    assert len(evidence) == 1
    assert evidence[0]["status"] == "NOT_SUPPORTED"
    assert "excluded" in evidence[0]["value"].lower()


def test_junebar_recall_matches_a_specific_batch():
    result = recall_tool().execute(product_id=JUNEBAR_ID, batch="L1300")
    evidence = result.data["evidence"]
    assert evidence[0]["status"] == "SUPPORTED"


def test_unconfirmed_batch_is_unknown_not_a_fabricated_negative():
    result = recall_tool().execute(product_id=JUNEBAR_ID, batch="L9999")
    evidence = result.data["evidence"]
    assert evidence[0]["status"] == "UNKNOWN"
    assert evidence[0]["status"] != "NOT_SUPPORTED"


# -- requirement #12: Zingerman's historical vs. currently active ------------


def test_zingermans_recall_existed_historically():
    result = recall_tool().execute(product_id=ZINGERMANS_ID, lot="174250")
    evidence = result.data["evidence"]
    assert evidence[0]["status"] == "SUPPORTED"
    assert "174250" in evidence[0]["value"]


def test_zingermans_recall_is_not_currently_active():
    result = recall_tool().execute(product_id=ZINGERMANS_ID, lot="174250", status="current")
    evidence = result.data["evidence"]
    assert evidence[0]["status"] == "NOT_SUPPORTED"
    assert "not currently active" in evidence[0]["value"].lower()


def test_eridanous_recall_matches_by_upc():
    result = recall_tool().execute(product_id=ERIDANOUS_ID, upc="4056489125839")
    evidence = result.data["evidence"]
    assert evidence[0]["status"] == "SUPPORTED"


def test_recall_evidence_for_a_product_with_no_recall_record_is_unknown():
    result = recall_tool().execute(product_id=CHEERIOS_ID)
    evidence = result.data["evidence"]
    assert len(evidence) == 1
    assert evidence[0]["status"] == "UNKNOWN"
    assert evidence[0]["raw_data"] is None


# -- provenance is preserved for every benchmark evidence type ---------------


def test_benchmark_evidence_preserves_provenance_fields():
    result = certification_tool().execute(product_id=CHEERIOS_ID)
    item = result.data["evidence"][0]
    assert item["source_name"] == "OU Kosher"
    assert item["source_type"] == "certifier"
    assert item["source_reference"] == "https://oukosher.org/blessings-on-cereals/"
    assert item["tool_name"] == "get_certification_evidence"
    assert item["raw_data"]["evidence_id"] == "cert_cheerios_001"


# -- end-to-end: the Actor still chooses, the backend only changes the data --


def test_end_to_end_compound_query_against_benchmark_v1():
    script = [
        {
            "decision_summary": "identify the product first",
            "action": "identify_product",
            "arguments": {"query": "Saffron Road Chicken Tikka Masala"},
        },
        {
            "decision_summary": "need certification evidence for halal",
            "action": "get_certification_evidence",
            "arguments": {"product_id": SAFFRON_ID},
        },
        {
            "decision_summary": "need ingredient evidence for milk",
            "action": "get_ingredient_evidence",
            "arguments": {"product_id": SAFFRON_ID},
        },
        {
            "decision_summary": "both evidence types collected; sufficient to answer",
            "action": "finish",
            "arguments": {"answer": "Yes, halal certified; yes, contains milk."},
        },
    ]
    actor = ReActActor(MockLLMClient(script))
    orchestrator = ReActOrchestrator(actor, backend="benchmark_v1")

    state, trajectory, saved_path = orchestrator.run(
        "Is Saffron Road Chicken Tikka Masala halal and does it contain milk?"
    )

    assert state.status == RunStatus.ANSWERED
    assert state.resolved_product.product_id == SAFFRON_ID
    claim_types = {e.claim_type for e in state.evidence_collected}
    assert "certification" in claim_types
    assert "ingredient_or_allergen" in claim_types
    assert saved_path.exists()


def test_end_to_end_recall_query_with_scoping_parameters_against_benchmark_v1():
    script = [
        {
            "decision_summary": "identify the product first",
            "action": "identify_product",
            "arguments": {"query": "Zingerman's Peanut Butter Crush"},
        },
        {
            "decision_summary": "need recall evidence scoped to this lot and whether it's currently active",
            "action": "get_recall_evidence",
            "arguments": {"product_id": ZINGERMANS_ID, "lot": "174250", "status": "current"},
        },
        {
            "decision_summary": "recall exists historically but is not currently active; sufficient to answer",
            "action": "finish",
            "arguments": {"answer": "No, this recall is not currently active."},
        },
    ]
    actor = ReActActor(MockLLMClient(script))
    orchestrator = ReActOrchestrator(actor, backend="benchmark_v1")

    state, trajectory, saved_path = orchestrator.run("Is the Zingerman's Peanut Butter Crush Lot 174250 recall currently active?")

    assert state.status == RunStatus.ANSWERED
    recall_evidence = [e for e in state.evidence_collected if e.claim_type == "recall"]
    assert len(recall_evidence) == 1
    assert recall_evidence[0].status == "NOT_SUPPORTED"

    # the optional scoping arguments actually reached the tool call, logged in the trajectory
    recall_steps = [s for s in trajectory.steps if s.tool_name == "get_recall_evidence"]
    assert recall_steps[0].tool_input == {"product_id": ZINGERMANS_ID, "lot": "174250", "status": "current"}
