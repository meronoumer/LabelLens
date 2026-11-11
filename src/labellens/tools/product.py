"""Product model, fixture loading, and the identify_product tool."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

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
      -> exact name (case-insensitive) -> query contained in name ->
      name contained in query.
    - "benchmark_v1": the frozen research snapshot in
      data/snapshots/benchmark_v1/products.json. Same cascade, plus an
      alias lookup (products.json ships an `aliases` list per product):
      exact product_id -> exact UPC -> exact name -> exact alias -> query
      contained in name -> query contained in alias -> name contained in
      query -> alias contained in query.

    The last tier(s) in each cascade are the reverse of the usual
    "is the query a substring of the candidate" check: they test whether
    the candidate (name/alias) is a substring of a longer, more
    descriptive query -- e.g. a natural phrase like "single-serve
    Popsicle Jolly Rancher product" contains the alias "Popsicle Jolly
    Rancher" verbatim, even though the query is far longer than the
    alias. Both directions are still exact substring containment, not
    fuzzy/similarity matching, so "no real match" still returns None
    rather than a guessed "closest" product. If the reverse check finds
    more than one distinct product whose name/alias is contained in the
    query, that's treated as ambiguous and returns None too -- picking
    one would be guessing among candidates that are each equally valid
    textual matches.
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
            match = IdentifyProductTool._find_unique_reverse_match(query_lower, records, lambda r: [r["name"]])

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

        return IdentifyProductTool._find_unique_reverse_match(
            query_lower, records, lambda r: [r["name"], *r.get("aliases", [])]
        )

    @staticmethod
    def _find_unique_reverse_match(
        query_lower: str, records: list[dict], candidate_texts: Callable[[dict], list[str]]
    ) -> Optional[dict]:
        """The reverse of "is the query contained in a candidate string": is a
        candidate string (a product's name and/or aliases, as supplied by
        `candidate_texts`) contained verbatim inside the query?

        Returns a record only when exactly one distinct product_id
        qualifies. If zero qualify, returns None (no match). If more than
        one distinct product qualifies, also returns None rather than
        arbitrarily picking the first one -- when multiple products' own
        names/aliases are each genuinely contained in the query, there is
        no textual basis here to prefer one over another, so this stays
        unresolved rather than guessing.
        """
        matched: dict[str, dict] = {}
        for record in records:
            texts = [text for text in candidate_texts(record) if text]
            if any(text.lower() in query_lower for text in texts):
                matched[record["product_id"]] = record
        if len(matched) == 1:
            return next(iter(matched.values()))
        return None
