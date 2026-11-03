"""Product model, fixture loading, and the identify_product tool."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from labellens.serialization import Serializable
from labellens.tools.base import Tool, ToolResult
from labellens.tools.snapshot import DEFAULT_SNAPSHOT_DIR, load_snapshot_products

# src/labellens/tools/product.py -> tools -> labellens -> src -> repo root
DEFAULT_FIXTURE_PATH = Path(__file__).resolve().parents[3] / "data" / "fixtures" / "products.json"


@dataclass
class Product(Serializable):
    """A packaged-food product resolved from a user's query."""

    product_id: str
    name: str
    brand: Optional[str] = None
    barcode: Optional[str] = None


def load_fixture_products(path: Path = DEFAULT_FIXTURE_PATH) -> list[dict]:
    """Load the raw fixture product records (dicts, not just Product fields).

    Returns the full fixture dict per product (including ingredients /
    allergen_statement / ingredients_available) since ingredients.py needs
    those fields too; `IdentifyProductTool` only reads the Product-shaped
    subset.
    """
    with path.open(encoding="utf-8") as f:
        return json.load(f)


class IdentifyProductTool(Tool):
    """Resolve a free-text name, barcode, or product_id to a Product.

    Two data backends, selected by `backend`:
    - "fixture" (default): the synthetic data/fixtures/products.json used
      by unit tests. Matches in order: exact product_id -> exact barcode
      -> exact name (case-insensitive) -> substring of name.
    - "benchmark_v1": the frozen research snapshot in
      data/snapshots/benchmark_v1/products.json. Same cascade, plus an
      alias lookup (products.json ships an `aliases` list per product),
      inserted between exact-name and substring matching so an alias
      match is never weaker evidence than a substring guess. Both modes
      stay conservative on purpose — only exact or substring containment,
      no fuzzy/similarity matching — so a query with no real match
      returns None rather than a guessed "closest" product.
    """

    name = "identify_product"
    description = "Resolve a product_id, barcode, or name to a Product using fixture or benchmark_v1 data."

    def __init__(
        self,
        fixture_path: Path = DEFAULT_FIXTURE_PATH,
        backend: str = "fixture",
        snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR,
    ) -> None:
        self.fixture_path = fixture_path
        self.backend = backend
        self.snapshot_dir = snapshot_dir

    def execute(self, product_query: str) -> ToolResult:
        if self.backend == "benchmark_v1":
            return self._execute_benchmark(product_query)
        return self._execute_fixture(product_query)

    def _execute_fixture(self, product_query: str) -> ToolResult:
        records = load_fixture_products(self.fixture_path)
        query_lower = product_query.strip().lower()

        match = None
        for record in records:
            if record["product_id"] == product_query:
                match = record
                break
        if match is None:
            for record in records:
                if record.get("barcode") and record["barcode"] == product_query:
                    match = record
                    break
        if match is None:
            for record in records:
                if record["name"].lower() == query_lower:
                    match = record
                    break
        if match is None:
            for record in records:
                if query_lower in record["name"].lower():
                    match = record
                    break

        if match is None:
            return ToolResult(success=True, data={"product": None}, error=None)

        product = Product(
            product_id=match["product_id"],
            name=match["name"],
            brand=match.get("brand"),
            barcode=match.get("barcode"),
        )
        return ToolResult(success=True, data={"product": product.to_dict()})

    def _execute_benchmark(self, product_query: str) -> ToolResult:
        records = load_snapshot_products(self.snapshot_dir)
        match = self._match_benchmark_record(product_query, records)

        if match is None:
            return ToolResult(success=True, data={"product": None}, error=None)

        product = Product(
            product_id=match["product_id"],
            name=match["name"],
            brand=match.get("brand"),
            barcode=match.get("gtin_or_upc"),
        )
        return ToolResult(success=True, data={"product": product.to_dict()})

    @staticmethod
    def _match_benchmark_record(product_query: str, records: list[dict]) -> Optional[dict]:
        query_lower = product_query.strip().lower()

        for record in records:
            if record["product_id"] == product_query:
                return record
        for record in records:
            upc = record.get("gtin_or_upc")
            if upc and upc == product_query:
                return record
        for record in records:
            if record["name"].lower() == query_lower:
                return record
        for record in records:
            if any(alias.lower() == query_lower for alias in record.get("aliases", [])):
                return record
        for record in records:
            if query_lower in record["name"].lower():
                return record
        for record in records:
            if any(query_lower in alias.lower() for alias in record.get("aliases", [])):
                return record
        return None
