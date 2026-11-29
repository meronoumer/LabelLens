"""Builds the avatar_v1 reproducibility record.

Mirrors baseline_v1's config.json in spirit (model, commit SHA, instruction
hashes, test status, timestamp), but also records what's specific to this
experiment: the Comparator's own model/instructions, and *both* the
baseline and optimized Actor instruction hashes side by side, so the
causal change between the two arms stays auditable after the fact.

If the optimized instructions don't exist yet (the Comparator hasn't been
run/accepted), the relevant fields are explicitly marked pending rather
than fabricated or silently omitted.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from labellens.agent.llm_client import DEFAULT_MODEL, SYSTEM_INSTRUCTIONS
from labellens.agent.react_actor import TOOL_DESCRIPTIONS
from labellens.comparator import COMPARATOR_INSTRUCTIONS


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def git_commit_sha(repo_root: Path) -> Optional[str]:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()
    except Exception:
        return None


def build_avatar_config(
    *,
    repo_root: Path,
    benchmark_v2_path: Path,
    optimized_instructions: Optional[str],
    comparator_model: str,
    model: Optional[str] = None,
    test_status: Optional[dict] = None,
) -> dict:
    benchmark_v2_text = benchmark_v2_path.read_text(encoding="utf-8")

    return {
        "record_type": "avatar_v1_reproducibility_config",
        "experiment_id": "avatar_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": {"commit_sha": git_commit_sha(repo_root)},
        "llm": {
            "model": model or DEFAULT_MODEL,
            "provider": "openai",
        },
        "actor": {
            "baseline_instructions_sha256": _sha256(SYSTEM_INSTRUCTIONS),
            "optimized_instructions_sha256": _sha256(optimized_instructions) if optimized_instructions else None,
            "optimized_instructions_status": "recorded" if optimized_instructions else "pending_comparator_run",
            "tool_descriptions_sha256": _sha256(json.dumps(TOOL_DESCRIPTIONS, sort_keys=True)),
        },
        "benchmark_v2": {
            "path": str(benchmark_v2_path),
            "sha256": _sha256(benchmark_v2_text),
        },
        "comparator": {
            "model": comparator_model,
            "instructions_sha256": _sha256(COMPARATOR_INSTRUCTIONS),
            "instructions_verbatim": COMPARATOR_INSTRUCTIONS,
        },
        "test_status": test_status or {"status": "not_recorded"},
    }
