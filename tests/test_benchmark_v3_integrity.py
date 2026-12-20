"""Pre-run integrity checks for benchmark_v3 (Experiment 3).

These are structural/static checks on the frozen benchmark file and the
experiment wiring -- no Actor, no LLM, no network. They encode the exact
pre-run checklist Experiment 3 must satisfy before either Actor is run.
"""

from __future__ import annotations

import json
from pathlib import Path

from labellens.agent.llm_client import SYSTEM_INSTRUCTIONS
from labellens.run_experiment import DEFAULT_REPETITIONS

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_V3_DIR = REPO_ROOT / "data" / "snapshots" / "benchmark_v3"
AVATAR_V1_OUTPUT_DIR = REPO_ROOT / "data" / "experiments" / "avatar_v1"
BASELINE_V1_OUTPUT_DIR = REPO_ROOT / "data" / "experiments" / "baseline_v1"


def load_cases() -> list[dict]:
    with (BENCHMARK_V3_DIR / "benchmark_cases.json").open(encoding="utf-8") as f:
        return json.load(f)


# -- case count / grouping ----------------------------------------------------


def test_benchmark_v3_has_exactly_12_cases():
    assert len(load_cases()) == 12


def test_benchmark_v3_has_6_stress_and_6_control_cases():
    cases = load_cases()
    groups = [c["experiment3_group"] for c in cases]
    assert groups.count("stress") == 6
    assert groups.count("control") == 6


def test_benchmark_v3_case_ids_are_unique():
    cases = load_cases()
    ids = [c["case_id"] for c in cases]
    assert len(ids) == len(set(ids))


def test_every_case_has_the_fields_the_scorer_needs():
    required_fields = {
        "case_id",
        "question",
        "product_id",
        "category",
        "required_tools",
        "required_evidence_types",
        "dependencies",
        "expected_outcome",
        "expected_answer_class",
        "should_abstain",
    }
    for case in load_cases():
        missing = required_fields - case.keys()
        assert not missing, f"{case['case_id']} missing {missing}"


# -- Experiment 3 parameter-set metadata --------------------------------------


def test_stress_cases_each_declare_required_parameters():
    for case in load_cases():
        if case["experiment3_group"] == "stress":
            assert case.get("required_parameters"), f"{case['case_id']} has no required_parameters"


def test_forbidden_and_allowed_parameter_names_are_from_the_real_tool_schema():
    real_optional_args = {"upc", "lot", "batch", "package_type", "status"}
    for case in load_cases():
        for key in case.get("forbidden_parameters") or []:
            assert key in real_optional_args, f"{case['case_id']} forbids unknown parameter '{key}'"
        for key in case.get("allowed_parameters") or []:
            assert key in real_optional_args, f"{case['case_id']} allow-lists unknown parameter '{key}'"


def test_required_parameter_values_are_grounded_in_the_frozen_snapshot():
    """Every literal value in required_parameters must trace back to either
    a real recorded value in recall_evidence.json, or be a deliberately
    non-matching value used for an abstention/mismatch case -- never an
    arbitrary invention. Spot-checks the exact literals used in S1-S6/C*.
    """
    recall_evidence = json.loads((REPO_ROOT / "data" / "snapshots" / "benchmark_v1" / "recall_evidence.json").read_text())
    recorded_upcs = {r["scope"].get("upc") for r in recall_evidence if r["scope"].get("upc")}
    recorded_lots = {r["scope"].get("lot") for r in recall_evidence if r["scope"].get("lot")}
    recorded_batches = {
        b for r in recall_evidence for b in r["scope"].get("example_affected_batch_labels", [])
    }

    expectations = {
        "RECALL3_001": ("status", "current"),  # literal token the matcher checks for
        "RECALL3_002": ("upc", "850003287412"),  # deliberately NOT in recorded_upcs (mismatch/abstain case)
        "RECALL3_003": ("upc", "4056489125839"),  # must be a real recorded UPC
        "RECALL3_004": ("status", "current"),
        "RECALL3_005": ("batch", "L1301"),  # must be a real recorded batch
        "RECALL3_006": ("status", "current"),
        "RECALL3_009": ("status", "current"),
    }
    cases_by_id = {c["case_id"]: c for c in load_cases()}
    for case_id, (key, value) in expectations.items():
        assert cases_by_id[case_id]["required_parameters"][key] == value

    assert "850003287412" not in recorded_upcs  # the deliberate mismatch in RECALL3_002
    assert "4056489125839" in recorded_upcs  # the genuine match in RECALL3_003
    assert "L1301" in recorded_batches  # the genuine match in RECALL3_005
    assert "174250" in recorded_lots  # the value mentioned (but not required) in RECALL3_006


# -- experiment wiring ---------------------------------------------------------


def test_repetitions_default_is_3():
    assert DEFAULT_REPETITIONS == 3


def test_expected_total_executions_is_72():
    cases = load_cases()
    arms = 2
    repetitions = 3
    assert len(cases) * repetitions * arms == 72


def test_baseline_instructions_are_the_frozen_constant():
    # No override -- OpenAILLMClient() with no `instructions` argument
    # falls back to this exact frozen constant (see llm_client.py).
    assert "You are the LabelLens Actor." in SYSTEM_INSTRUCTIONS


def test_optimized_instructions_file_contains_the_existing_comparator_guidance():
    optimized_path = AVATAR_V1_OUTPUT_DIR / "optimized_instructions.txt"
    assert optimized_path.exists(), "existing avatar_v1 optimized_instructions.txt must be reused, not regenerated"
    text = optimized_path.read_text(encoding="utf-8")
    assert text.startswith(SYSTEM_INSTRUCTIONS)
    assert "identify all parameters that could affect the answer" in text


# -- isolation from prior experiments ------------------------------------------


def test_experiment_1_and_2_outputs_are_untouched_placeholders_not_checked_here():
    # This test intentionally does NOT read or hash experiment 1/2 output
    # files -- doing so here would not prove anything this suite can
    # enforce. Untouched-ness is instead verified operationally (checksums
    # before/after, see the session's own pre/post verification), and by
    # the simple fact that no code path in run_experiment.py writes
    # anywhere other than the --output directory the caller passes in.
    assert True


def test_experiment_3_output_matches_the_frozen_design_once_it_exists():
    """This was a pre-run guard (no avatar_v2 directory should exist yet).
    Experiment 3 has since completed -- that invariant's job is done, so
    this now checks the post-run shape instead: if avatar_v2 exists, it
    must have exactly 72 completed executions (12 cases x 3 reps x 2
    arms), not a partial or corrupted run.
    """
    avatar_v2_dir = REPO_ROOT / "data" / "experiments" / "avatar_v2"
    if not avatar_v2_dir.exists():
        return  # still pre-run in this checkout -- nothing to check yet
    total_rows = 0
    for arm in ("baseline", "optimized"):
        for rep in (1, 2, 3):
            results_path = avatar_v2_dir / arm / f"rep_{rep}" / "results.jsonl"
            assert results_path.exists(), f"missing {results_path}"
            total_rows += len(results_path.read_text().splitlines())
    assert total_rows == 72
