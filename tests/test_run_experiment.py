"""Tests for the avatar_v1 experiment orchestration (src/labellens/run_experiment.py).

`run_arm` is tested with an injected MockLLMClient factory -- no network,
no API key. The baseline/optimized OpenAILLMClient factories are tested
separately with a monkeypatched (fake, never-sent) OPENAI_API_KEY, since
merely constructing an OpenAILLMClient doesn't make a network call --
only `.generate_decision()` would, and these tests never call that.
"""

from __future__ import annotations

import json

from labellens.agent.llm_client import SYSTEM_INSTRUCTIONS, OpenAILLMClient
from labellens.agent.llm_client import MockLLMClient
from labellens.run_experiment import baseline_llm_client_factory, optimized_llm_client_factory_for, run_arm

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
