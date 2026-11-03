"""Loading benchmark_v1: a frozen research snapshot of real products and
real-world evidence, kept entirely separate from the synthetic fixtures
used by unit tests (data/fixtures/products.json).

Four files, each a flat JSON list keyed by product_id:
products.json, ingredient_evidence.json, certification_evidence.json,
recall_evidence.json. See data/snapshots/benchmark_v1/README.md.
"""

from __future__ import annotations

import json
from pathlib import Path

# src/labellens/tools/snapshot.py -> tools -> labellens -> src -> repo root
DEFAULT_SNAPSHOT_DIR = Path(__file__).resolve().parents[3] / "data" / "snapshots" / "benchmark_v1"


def _load_json_list(filename: str, snapshot_dir: Path) -> list[dict]:
    with (snapshot_dir / filename).open(encoding="utf-8") as f:
        return json.load(f)


def load_snapshot_products(snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR) -> list[dict]:
    return _load_json_list("products.json", snapshot_dir)


def load_snapshot_ingredient_evidence(snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR) -> list[dict]:
    return _load_json_list("ingredient_evidence.json", snapshot_dir)


def load_snapshot_certification_evidence(snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR) -> list[dict]:
    return _load_json_list("certification_evidence.json", snapshot_dir)


def load_snapshot_recall_evidence(snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR) -> list[dict]:
    return _load_json_list("recall_evidence.json", snapshot_dir)
