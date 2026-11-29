"""Tests for the avatar_v1 experiment orchestration (src/labellens/run_experiment.py).

`run_arm` is tested with an injected MockLLMClient factory -- no network,
no API key. The baseline/optimized OpenAILLMClient factories are tested
separately with a monkeypatched (fake, never-sent) OPENAI_API_KEY, since
merely constructing an OpenAILLMClient doesn't make a network call --
only `.generate_decision()` would, and these tests never call that.
"""

from __future__ import annotations

import json
import sys

import pytest

from labellens.agent.llm_client import SYSTEM_INSTRUCTIONS, OpenAILLMClient
from labellens.agent.llm_client import MockLLMClient
from labellens.run_experiment import (
    RateLimitStop,
    baseline_llm_client_factory,
    main as run_experiment_main,
    optimized_llm_client_factory_for,
    run_arm,
)

CASES = [
    {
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
]

CASES_TWO = CASES + [
    {
        "case_id": "CERT_002",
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
]


def cheerios_script() -> list[dict]:
    return [
        {"decision_summary": "identify", "action": "identify_product", "arguments": {"query": "cheerios_original_12oz"}},
        {
            "decision_summary": "need certification evidence",
            "action": "get_certification_evidence",
            "arguments": {"product_id": "cheerios_original_12oz"},
        },
        {"decision_summary": "sufficient", "action": "finish", "arguments": {"answer": "Yes, certified kosher."}},
    ]


def make_repeating_factory():
    """A zero-arg factory that hands out a fresh MockLLMClient with the
    same script every time it's called -- enough for N reps x 1 case."""

    def factory():
        return MockLLMClient(cheerios_script())

    return factory


# -- run_arm orchestration: reps and directory separation -------------------


def test_run_arm_creates_one_separate_rep_directory_per_repetition(tmp_path):
    rep_dirs = run_arm("baseline", CASES, tmp_path, repetitions=3, llm_client_factory=make_repeating_factory())

    assert len(rep_dirs) == 3
    assert [d.name for d in rep_dirs] == ["rep_1", "rep_2", "rep_3"]
    for rep_dir in rep_dirs:
        assert rep_dir.parent.name == "baseline"
        assert (rep_dir / "results.jsonl").exists()
        assert (rep_dir / "trajectories" / "CERT_001.json").exists()


def test_run_arm_reps_do_not_overwrite_each_other(tmp_path):
    rep_dirs = run_arm("optimized", CASES, tmp_path, repetitions=3, llm_client_factory=make_repeating_factory())

    run_ids = set()
    for rep_dir in rep_dirs:
        saved = json.loads((rep_dir / "trajectories" / "CERT_001.json").read_text())
        run_ids.add(saved["run_id"])
    assert len(run_ids) == 3  # three genuinely independent runs, not one run copied three times


def test_baseline_and_optimized_arms_land_in_separate_subtrees(tmp_path):
    run_arm("baseline", CASES, tmp_path, repetitions=1, llm_client_factory=make_repeating_factory())
    run_arm("optimized", CASES, tmp_path, repetitions=1, llm_client_factory=make_repeating_factory())

    assert (tmp_path / "baseline" / "rep_1" / "results.jsonl").exists()
    assert (tmp_path / "optimized" / "rep_1" / "results.jsonl").exists()


# -- Actor construction: optimized differs from baseline only in instructions --


def test_baseline_factory_uses_the_unmodified_frozen_instructions(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")  # never sent anywhere; construction makes no network call

    client = baseline_llm_client_factory()

    assert isinstance(client, OpenAILLMClient)
    assert client.instructions == SYSTEM_INSTRUCTIONS


def test_optimized_factory_uses_the_given_instructions_only(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    custom = SYSTEM_INSTRUCTIONS + " Extra guidance."
    factory = optimized_llm_client_factory_for(custom)

    client = factory()

    assert isinstance(client, OpenAILLMClient)
    assert client.instructions == custom
    assert client.instructions != SYSTEM_INSTRUCTIONS


def test_baseline_and_optimized_clients_use_the_same_model(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    baseline_client = baseline_llm_client_factory()
    optimized_client = optimized_llm_client_factory_for(SYSTEM_INSTRUCTIONS + " x")()

    assert baseline_client.model == optimized_client.model  # only instructions differ, nothing else


# -- resume: skip/rerun/missing/no-overwrite/separation/mid-rep interruption --


class RateLimitError(Exception):
    """Named to match what run_baseline.run_benchmark records for a real
    openai.RateLimitError: f"{type(exc).__name__}: {exc}" -- the detection
    in run_experiment only looks at that string (type(exc).__name__ ==
    "RateLimitError"), so a same-named local exception exercises the exact
    same code path as the real openai.RateLimitError would, without
    depending on the openai package's internals."""


def make_factory_that_rate_limits_after(n_successes: int):
    """A zero-arg factory handing out working MockLLMClients for the first
    `n_successes` calls, then raising a RateLimitError-named exception on
    every call after that -- simulating hitting the real API's rate limit
    partway through a repetition."""
    calls = {"count": 0}

    def factory():
        calls["count"] += 1
        if calls["count"] > n_successes:
            raise RateLimitError("Rate limit exceeded for requests")
        return MockLLMClient(cheerios_script())

    return factory


def test_resume_skips_a_completed_case_without_calling_the_llm_again(tmp_path):
    run_arm("baseline", CASES, tmp_path, repetitions=1, llm_client_factory=make_repeating_factory())
    rep_dir = tmp_path / "baseline" / "rep_1"
    original_trajectory = (rep_dir / "trajectories" / "CERT_001.json").read_text()
    original_results = (rep_dir / "results.jsonl").read_text()

    def factory_that_must_not_be_called():
        raise AssertionError("resume must not call the LLM for an already-complete case")

    run_arm(
        "baseline", CASES, tmp_path, repetitions=1, llm_client_factory=factory_that_must_not_be_called, resume=True
    )

    assert (rep_dir / "trajectories" / "CERT_001.json").read_text() == original_trajectory
    assert (rep_dir / "results.jsonl").read_text() == original_results


def test_resume_reruns_a_case_whose_only_existing_result_was_an_infrastructure_error(tmp_path):
    rep_dir = tmp_path / "baseline" / "rep_1"
    rep_dir.mkdir(parents=True)
    failed_row = {"case_id": "CERT_001", "infrastructure_error": True, "infrastructure_error_message": "RateLimitError: boom"}
    (rep_dir / "results.jsonl").write_text(json.dumps(failed_row) + "\n")

    run_arm("baseline", CASES, tmp_path, repetitions=1, llm_client_factory=make_repeating_factory(), resume=True)

    rows = [json.loads(line) for line in (rep_dir / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["case_id"] == "CERT_001"
    assert rows[0]["infrastructure_error"] is False


def test_resume_runs_a_case_with_no_existing_result_at_all(tmp_path):
    rep_dirs = run_arm("baseline", CASES, tmp_path, repetitions=1, llm_client_factory=make_repeating_factory(), resume=True)

    rows = [json.loads(line) for line in (rep_dirs[0] / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["infrastructure_error"] is False


def test_resume_does_not_overwrite_or_touch_a_valid_completed_trajectory_file(tmp_path):
    run_arm("baseline", CASES_TWO, tmp_path, repetitions=1, llm_client_factory=make_repeating_factory())
    rep_dir = tmp_path / "baseline" / "rep_1"
    first_run_id = json.loads((rep_dir / "trajectories" / "CERT_001.json").read_text())["run_id"]

    # Force CERT_002 to look like an infrastructure failure so it needs a rerun,
    # while CERT_001 stays genuinely complete.
    rows = [json.loads(line) for line in (rep_dir / "results.jsonl").read_text().splitlines()]
    for row in rows:
        if row["case_id"] == "CERT_002":
            row["infrastructure_error"] = True
    (rep_dir / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    run_arm("baseline", CASES_TWO, tmp_path, repetitions=1, llm_client_factory=make_repeating_factory(), resume=True)

    second_run_id = json.loads((rep_dir / "trajectories" / "CERT_001.json").read_text())["run_id"]
    assert second_run_id == first_run_id  # untouched -- not regenerated


def test_baseline_and_optimized_remain_separated_under_resume(tmp_path):
    run_arm("baseline", CASES, tmp_path, repetitions=1, llm_client_factory=make_repeating_factory(), resume=True)
    run_arm("optimized", CASES, tmp_path, repetitions=1, llm_client_factory=make_repeating_factory(), resume=True)

    baseline_rows = [
        json.loads(line) for line in (tmp_path / "baseline" / "rep_1" / "results.jsonl").read_text().splitlines()
    ]
    optimized_rows = [
        json.loads(line) for line in (tmp_path / "optimized" / "rep_1" / "results.jsonl").read_text().splitlines()
    ]
    assert len(baseline_rows) == 1
    assert len(optimized_rows) == 1  # optimized's resume wasn't satisfied by baseline's completed case


def test_rate_limit_mid_repetition_stops_cleanly_and_resume_completes_the_rest(tmp_path):
    rep_dir = tmp_path / "baseline" / "rep_1"

    with pytest.raises(RateLimitStop):
        run_arm(
            "baseline",
            CASES_TWO,
            tmp_path,
            repetitions=1,
            llm_client_factory=make_factory_that_rate_limits_after(1),
        )

    # The case that succeeded before the rate limit, plus the one rate-limited
    # case itself (recorded as an infrastructure error, same as the existing
    # non-resumable pipeline already does) -- but none of the cases after it,
    # since the run stopped immediately rather than attempting them.
    rows = [json.loads(line) for line in (rep_dir / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    rows_by_id = {r["case_id"]: r for r in rows}
    assert rows_by_id["CERT_001"]["infrastructure_error"] is False
    assert rows_by_id["CERT_002"]["infrastructure_error"] is True
    first_trajectory_before = (rep_dir / "trajectories" / "CERT_001.json").read_text()

    run_arm("baseline", CASES_TWO, tmp_path, repetitions=1, llm_client_factory=make_repeating_factory(), resume=True)

    rows_after = [json.loads(line) for line in (rep_dir / "results.jsonl").read_text().splitlines()]
    assert len(rows_after) == 2
    assert {r["case_id"] for r in rows_after} == {"CERT_001", "CERT_002"}
    assert all(r["infrastructure_error"] is False for r in rows_after)
    assert (rep_dir / "trajectories" / "CERT_001.json").read_text() == first_trajectory_before


def test_main_refuses_without_resume_when_existing_results_are_present(tmp_path, monkeypatch):
    rep_dir = tmp_path / "baseline" / "rep_1"
    rep_dir.mkdir(parents=True)
    (rep_dir / "results.jsonl").write_text(json.dumps({"case_id": "CERT_001", "infrastructure_error": False}) + "\n")

    monkeypatch.setattr(
        sys, "argv", ["run_experiment", "--output", str(tmp_path), "--arm", "baseline", "--repetitions", "1"]
    )

    with pytest.raises(RuntimeError, match="Refusing to proceed without --resume"):
        run_experiment_main()
