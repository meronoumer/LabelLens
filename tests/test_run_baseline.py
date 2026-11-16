"""Tests for the baseline runner's plumbing (src/labellens/run_baseline.py).

These inject a MockLLMClient factory -- no network call, no API key,
never touches OpenAILLMClient. They verify that run_benchmark()/write_outputs()
wire trajectories, scoring, and file output together correctly; they are not
about Actor behavior (already covered elsewhere) or scoring correctness
(covered in test_scoring.py).
"""

from __future__ import annotations

import csv
import json

from labellens.agent.llm_client import MockLLMClient
from labellens.run_baseline import run_benchmark, write_outputs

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

ABSTAIN_CASE = {
    "case_id": "ABSTAIN_001",
    "question": "Is this SNICKERS bar halal?",
    "product_id": "snickers_single_186oz",
    "category": "missing_evidence",
    "difficulty": "hard",
    "required_tools": ["identify_product", "get_certification_evidence"],
    "required_evidence_types": ["certification"],
    "dependencies": [["identify_product", "get_certification_evidence"]],
    "expected_outcome": "abstain",
    "expected_answer_class": "unknown",
    "should_abstain": True,
}


def cheerios_script() -> list[dict]:
    return [
        {
            "decision_summary": "identify the product",
            "action": "identify_product",
            "arguments": {"query": "cheerios_original_12oz"},
        },
        {
            "decision_summary": "need certification evidence",
            "action": "get_certification_evidence",
            "arguments": {"product_id": "cheerios_original_12oz"},
        },
        {"decision_summary": "sufficient", "action": "finish", "arguments": {"answer": "Yes, certified kosher."}},
    ]


def abstain_script() -> list[dict]:
    return [
        {
            "decision_summary": "identify the product",
            "action": "identify_product",
            "arguments": {"query": "snickers_single_186oz"},
        },
        {
            "decision_summary": "need certification evidence",
            "action": "get_certification_evidence",
            "arguments": {"product_id": "snickers_single_186oz"},
        },
        {
            "decision_summary": "status unknown; cannot confirm",
            "action": "abstain",
            "arguments": {"reason": "Certification status is unknown."},
        },
    ]


def make_factory(scripts: list[list[dict]]):
    """Returns a zero-arg factory that hands out one MockLLMClient per call, in order."""
    scripts_iter = iter(scripts)

    def factory():
        return MockLLMClient(next(scripts_iter))

    return factory


def test_run_benchmark_saves_one_trajectory_file_per_case_named_by_case_id(tmp_path):
    cases = [CHEERIOS_CASE, ABSTAIN_CASE]
    factory = make_factory([cheerios_script(), abstain_script()])

    results = run_benchmark(cases, tmp_path, backend="benchmark_v1", llm_client_factory=factory)

    assert len(results) == 2
    cheerios_file = tmp_path / "trajectories" / "CERT_001.json"
    abstain_file = tmp_path / "trajectories" / "ABSTAIN_001.json"
    assert cheerios_file.exists()
    assert abstain_file.exists()

    saved = json.loads(cheerios_file.read_text())
    assert saved["query"] == "Is Original Cheerios kosher?"
    assert saved["final_status"] == "answered"


def test_run_benchmark_scores_each_case_correctly(tmp_path):
    cases = [CHEERIOS_CASE, ABSTAIN_CASE]
    factory = make_factory([cheerios_script(), abstain_script()])

    results = run_benchmark(cases, tmp_path, llm_client_factory=factory)

    cert_result, abstain_result = results
    assert cert_result["case_id"] == "CERT_001"
    assert cert_result["outcome_correct"] is True
    assert cert_result["infrastructure_error"] is False

    assert abstain_result["case_id"] == "ABSTAIN_001"
    assert abstain_result["outcome_correct"] is True
    assert abstain_result["abstention_correct"] is True


def test_run_benchmark_continues_after_an_infrastructure_error(tmp_path):
    def failing_factory():
        raise ConnectionError("simulated network failure")

    good_factory = make_factory([cheerios_script()])

    calls = {"count": 0}

    def mixed_factory():
        calls["count"] += 1
        if calls["count"] == 1:
            return failing_factory()  # raises
        return good_factory()

    results = run_benchmark([ABSTAIN_CASE, CHEERIOS_CASE], tmp_path, llm_client_factory=mixed_factory)

    assert len(results) == 2  # the batch did not abort after the first failure
    assert results[0]["case_id"] == "ABSTAIN_001"
    assert results[0]["infrastructure_error"] is True
    assert "ConnectionError" in results[0]["infrastructure_error_message"]
    assert results[0]["outcome_correct"] is None  # not scored as a failure

    assert results[1]["case_id"] == "CERT_001"
    assert results[1]["infrastructure_error"] is False
    assert results[1]["outcome_correct"] is True

    # the failed case produced no trajectory file; the successful one did
    assert not (tmp_path / "trajectories" / "ABSTAIN_001.json").exists()
    assert (tmp_path / "trajectories" / "CERT_001.json").exists()


def test_write_outputs_produces_jsonl_csv_and_aggregate_files(tmp_path):
    cases = [CHEERIOS_CASE, ABSTAIN_CASE]
    factory = make_factory([cheerios_script(), abstain_script()])
    results = run_benchmark(cases, tmp_path, llm_client_factory=factory)

    write_outputs(tmp_path, results)

    jsonl_path = tmp_path / "results.jsonl"
    csv_path = tmp_path / "results.csv"
    aggregate_path = tmp_path / "aggregate_metrics.json"
    assert jsonl_path.exists()
    assert csv_path.exists()
    assert aggregate_path.exists()

    jsonl_lines = jsonl_path.read_text().strip().splitlines()
    assert len(jsonl_lines) == 2
    parsed = [json.loads(line) for line in jsonl_lines]
    assert {row["case_id"] for row in parsed} == {"CERT_001", "ABSTAIN_001"}

    with csv_path.open(newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 2
    assert {row["case_id"] for row in csv_rows} == {"CERT_001", "ABSTAIN_001"}

    aggregate_metrics = json.loads(aggregate_path.read_text())
    assert aggregate_metrics["total_cases"] == 2
    assert aggregate_metrics["infrastructure_error_cases"] == 0
    assert "generated_at_utc" in aggregate_metrics


def test_write_outputs_handles_an_empty_result_set(tmp_path):
    write_outputs(tmp_path, [])
    assert (tmp_path / "results.jsonl").read_text() == ""
    aggregate_metrics = json.loads((tmp_path / "aggregate_metrics.json").read_text())
    assert aggregate_metrics["total_cases"] == 0
