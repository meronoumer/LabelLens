"""The get_ingredient_evidence tool."""

from __future__ import annotations

from pathlib import Path

from labellens.evidence.models import EVIDENCE_STATUS_UNKNOWN, Evidence
from labellens.tools.base import Tool, ToolResult
from labellens.tools.product import DEFAULT_FIXTURE_PATH, load_fixture_products
from labellens.tools.snapshot import DEFAULT_SNAPSHOT_DIR, load_snapshot_ingredient_evidence

SOURCE_NAME = "fixture_product_database"
SOURCE_TYPE = "product_database"

BENCHMARK_SOURCE_NAME = "benchmark_v1_snapshot"


class GetIngredientEvidenceTool(Tool):
    """Fetch ingredient/allergen evidence for an already-identified product.

    Two data backends, selected by `backend`:
    - "fixture" (default): emits one Evidence per ingredient-list entry
      (claim_type="ingredient") plus one for the allergen statement
      (claim_type="allergen"), from data/fixtures/products.json. Returns
      an empty list if the fixture marks ingredient data unavailable.
    - "benchmark_v1": emits one Evidence per matching record in
      data/snapshots/benchmark_v1/ingredient_evidence.json
      (claim_type="ingredient_or_allergen", matching the snapshot's own
      granularity — one frozen research record per product, not
      re-split per ingredient). status is the record's own SUPPORTED /
      UNKNOWN value, preserved verbatim. If no record exists for the
      product at all, returns one explicit UNKNOWN Evidence rather than
      an empty list, so "no data" stays distinguishable from "checked."

    Retrieval stays dumb/complete either way — deciding which evidence is
    *relevant* to a given question is the Actor's job, not this tool's.
    """

    name = "get_ingredient_evidence"
    description = "Return ingredient/allergen Evidence for a product_id using fixture or benchmark_v1 data."

    def __init__(
        self,
        fixture_path: Path = DEFAULT_FIXTURE_PATH,
        backend: str = "fixture",
        snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR,
    ) -> None:
        self.fixture_path = fixture_path
        self.backend = backend
        self.snapshot_dir = snapshot_dir

    def execute(self, product_id: str) -> ToolResult:
        if self.backend == "benchmark_v1":
            return self._execute_benchmark(product_id)
        return self._execute_fixture(product_id)

    def _execute_fixture(self, product_id: str) -> ToolResult:
        records = load_fixture_products(self.fixture_path)
        record = next((r for r in records if r["product_id"] == product_id), None)

        if record is None or not record.get("ingredients_available", False):
            return ToolResult(success=True, data={"evidence": []})

        evidence_items: list[Evidence] = []
        for ingredient in record.get("ingredients", []):
            evidence_items.append(
                Evidence(
                    claim_type="ingredient",
                    value=ingredient,
                    product_id=product_id,
                    source_name=SOURCE_NAME,
                    source_type=SOURCE_TYPE,
                    source_reference=str(self.fixture_path),
                    tool_name=self.name,
                    raw_data={"ingredients": record.get("ingredients", [])},
                )
            )

        allergen_statement = record.get("allergen_statement")
        if allergen_statement:
            evidence_items.append(
                Evidence(
                    claim_type="allergen",
                    value=allergen_statement,
                    product_id=product_id,
                    source_name=SOURCE_NAME,
                    source_type=SOURCE_TYPE,
                    source_reference=str(self.fixture_path),
                    tool_name=self.name,
                    raw_data={"allergen_statement": allergen_statement},
                )
            )

        return ToolResult(success=True, data={"evidence": [e.to_dict() for e in evidence_items]})

    def _execute_benchmark(self, product_id: str) -> ToolResult:
        records = load_snapshot_ingredient_evidence(self.snapshot_dir)
        matches = [r for r in records if r["product_id"] == product_id]

        if not matches:
            unknown = Evidence(
                claim_type="ingredient_or_allergen",
                value="No ingredient/allergen evidence is available for this product in benchmark_v1.",
                status=EVIDENCE_STATUS_UNKNOWN,
                product_id=product_id,
                source_name=BENCHMARK_SOURCE_NAME,
                source_type="no_matching_record",
                source_reference=str(self.snapshot_dir / "ingredient_evidence.json"),
                tool_name=self.name,
                raw_data=None,
            )
            return ToolResult(success=True, data={"evidence": [unknown.to_dict()]})

        evidence_items = [self._build_benchmark_evidence(product_id, record) for record in matches]
        return ToolResult(success=True, data={"evidence": [e.to_dict() for e in evidence_items]})

    def _build_benchmark_evidence(self, product_id: str, record: dict) -> Evidence:
        status = record.get("status", EVIDENCE_STATUS_UNKNOWN)
        ingredients = record.get("ingredients_summary") or []
        allergen = record.get("allergen_statement") or {}
        contains = allergen.get("contains") or []
        may_contain = allergen.get("may_contain") or []

        parts = []
        if ingredients:
            parts.append(f"Ingredients include: {', '.join(ingredients)}.")
        if contains:
            parts.append(f"Contains: {', '.join(contains)}.")
        if may_contain:
            parts.append(f"May contain: {', '.join(may_contain)}.")
        value = " ".join(parts) if parts else "Ingredient/allergen evidence is insufficient for this product."

        source = record.get("source", {})
        return Evidence(
            claim_type=record.get("claim_type", "ingredient_or_allergen"),
            value=value,
            status=status,
            product_id=product_id,
            source_name=source.get("organization", BENCHMARK_SOURCE_NAME),
            source_type=source.get("source_type", "unknown"),
            source_reference=source.get("url"),
            tool_name=self.name,
            raw_data=record,
        )
