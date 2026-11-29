"""Tests for the avatar_v1 reproducibility record builder
(src/labellens/experiment_config.py). No network, no API key.
"""

from __future__ import annotations

from pathlib import Path

from labellens.agent.llm_client import SYSTEM_INSTRUCTIONS
from labellens.experiment_config import build_avatar_config

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_V2_PATH = REPO_ROOT / "data" / "snapshots" / "benchmark_v2" / "benchmark_cases.json"


def test_config_marks_optimized_instructions_pending_when_not_yet_available():
    config = build_avatar_config(
        repo_root=REPO_ROOT,
        benchmark_v2_path=BENCHMARK_V2_PATH,
        optimized_instructions=None,
        comparator_model="gpt-6-luna",
    )

    assert config["actor"]["optimized_instructions_sha256"] is None
    assert config["actor"]["optimized_instructions_status"] == "pending_comparator_run"


def test_config_records_optimized_instructions_hash_when_available():
    optimized = SYSTEM_INSTRUCTIONS + " Extra guidance."
    config = build_avatar_config(
        repo_root=REPO_ROOT,
        benchmark_v2_path=BENCHMARK_V2_PATH,
        optimized_instructions=optimized,
        comparator_model="gpt-6-luna",
    )

    assert config["actor"]["optimized_instructions_sha256"] is not None
    assert config["actor"]["optimized_instructions_status"] == "recorded"
    assert config["actor"]["optimized_instructions_sha256"] != config["actor"]["baseline_instructions_sha256"]


def test_config_baseline_instructions_hash_matches_the_live_frozen_constant():
    import hashlib

    config = build_avatar_config(
        repo_root=REPO_ROOT,
        benchmark_v2_path=BENCHMARK_V2_PATH,
        optimized_instructions=None,
        comparator_model="gpt-6-luna",
    )

    expected = hashlib.sha256(SYSTEM_INSTRUCTIONS.encode("utf-8")).hexdigest()
    assert config["actor"]["baseline_instructions_sha256"] == expected


def test_config_includes_git_commit_sha_and_benchmark_v2_hash():
    config = build_avatar_config(
        repo_root=REPO_ROOT,
        benchmark_v2_path=BENCHMARK_V2_PATH,
        optimized_instructions=None,
        comparator_model="gpt-6-luna",
    )

    assert config["git"]["commit_sha"] is not None
    assert len(config["git"]["commit_sha"]) == 40
    assert config["benchmark_v2"]["sha256"] is not None


def test_config_records_comparator_model_and_instructions():
    config = build_avatar_config(
        repo_root=REPO_ROOT,
        benchmark_v2_path=BENCHMARK_V2_PATH,
        optimized_instructions=None,
        comparator_model="gpt-9-strong",
    )

    assert config["comparator"]["model"] == "gpt-9-strong"
    assert "Compare the trajectories" in config["comparator"]["instructions_verbatim"]


def test_config_test_status_defaults_to_not_recorded_when_omitted():
    config = build_avatar_config(
        repo_root=REPO_ROOT,
        benchmark_v2_path=BENCHMARK_V2_PATH,
        optimized_instructions=None,
        comparator_model="gpt-6-luna",
    )
    assert config["test_status"] == {"status": "not_recorded"}


def test_config_test_status_can_be_supplied():
    config = build_avatar_config(
        repo_root=REPO_ROOT,
        benchmark_v2_path=BENCHMARK_V2_PATH,
        optimized_instructions=None,
        comparator_model="gpt-6-luna",
        test_status={"total": 147, "passed": 147, "failed": 0},
    )
    assert config["test_status"]["passed"] == 147
