"""The get_certification_evidence tool."""

from __future__ import annotations

from pathlib import Path

from labellens.evidence.models import (
    EVIDENCE_STATUS_FOUND,
    EVIDENCE_STATUS_NOT_FOUND,
    EVIDENCE_STATUS_UNKNOWN,
    Evidence,
)
from labellens.tools.base import Tool, ToolResult
from labellens.tools.product import DEFAULT_FIXTURE_PATH, load_fixture_products
from labellens.tools.snapshot import DEFAULT_SNAPSHOT_DIR, load_snapshot_certification_evidence

SOURCE_NAME = "fixture_product_database"
SOURCE_TYPE = "product_database"

BENCHMARK_SOURCE_NAME = "benchmark_v1_snapshot"


class GetCertificationEvidenceTool(Tool):
    """Fetch formal certification evidence (kosher, halal, gluten-free, ...) for a product.

    Never infers certification from ingredients — this only reports what is
    explicitly on file. Retrieval stays dumb/complete: returns one Evidence
    per certification record on file for the product, not just the one the
    question happens to be about. Deciding relevance is the Actor's job.

    Two data backends, selected by `backend`:
    - "fixture" (default): data/fixtures/products.json, status vocabulary
      FOUND / NOT_FOUND / UNKNOWN.
    - "benchmark_v1": data/snapshots/benchmark_v1/certification_evidence.json,
      status vocabulary SUPPORTED / NOT_SUPPORTED / UNKNOWN, preserved
      verbatim from the frozen record — never remapped to the fixture
      vocabulary, so the snapshot's own semantics stay intact.

    Either way, if no certification record exists for the product at all,
    returns exactly one Evidence item with status UNKNOWN rather than an
    empty list — "no data" and "checked, none found" are different claims
    and must stay distinguishable. UNKNOWN is never turned into a negative.
    """

    name = "get_certification_evidence"
    description = (
        "Return certification Evidence (e.g. kosher, halal, gluten-free) for a product_id using fixture or "
        "benchmark_v1 data. Each item's status distinguishes a definite positive, a definite negative, and "
        "unknown/insufficient evidence — the exact status tokens depend on the active data backend."
    )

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

        if record is None or not record.get("certifications_available", False):
            unknown = Evidence(
                claim_type="certification",
                value="Certification records are unavailable for this product.",
                status=EVIDENCE_STATUS_UNKNOWN,
                product_id=product_id,
                source_name=SOURCE_NAME,
                source_type=SOURCE_TYPE,
                source_reference=str(self.fixture_path),
                tool_name=self.name,
                raw_data=None,
            )
            return ToolResult(success=True, data={"evidence": [unknown.to_dict()]})

        evidence_items: list[Evidence] = []
        for entry in record.get("certifications", []):
            status = entry.get("status", EVIDENCE_STATUS_UNKNOWN)
            cert_type = entry.get("type", "unknown")
            if status == EVIDENCE_STATUS_FOUND:
                body = entry.get("certifying_body", "an unspecified certifying body")
                value = f"Certified {cert_type} by {body}."
            elif status == EVIDENCE_STATUS_NOT_FOUND:
                value = f"No {cert_type} certification found on file."
            else:
                value = f"{cert_type} certification status is unknown."
            evidence_items.append(
                Evidence(
                    claim_type="certification",
                    value=value,
                    status=status,
                    product_id=product_id,
                    source_name=SOURCE_NAME,
                    source_type=SOURCE_TYPE,
                    source_reference=str(self.fixture_path),
                    tool_name=self.name,
                    raw_data=entry,
                )
            )

        return ToolResult(success=True, data={"evidence": [e.to_dict() for e in evidence_items]})

    def _execute_benchmark(self, product_id: str) -> ToolResult:
        records = load_snapshot_certification_evidence(self.snapshot_dir)
        matches = [r for r in records if r["product_id"] == product_id]

        if not matches:
            unknown = Evidence(
                claim_type="certification",
                value="No certification evidence is available for this product in benchmark_v1.",
                status=EVIDENCE_STATUS_UNKNOWN,
                product_id=product_id,
                source_name=BENCHMARK_SOURCE_NAME,
                source_type="no_matching_record",
                source_reference=str(self.snapshot_dir / "certification_evidence.json"),
                tool_name=self.name,
                raw_data=None,
            )
            return ToolResult(success=True, data={"evidence": [unknown.to_dict()]})

        evidence_items = [self._build_benchmark_evidence(product_id, record) for record in matches]
        return ToolResult(success=True, data={"evidence": [e.to_dict() for e in evidence_items]})

    def _build_benchmark_evidence(self, product_id: str, record: dict) -> Evidence:
        status = record.get("status", EVIDENCE_STATUS_UNKNOWN)
        cert_type = record.get("certification_type", "unknown")
        value_field = record.get("value")
        note = record.get("note")

        if status == "SUPPORTED":
            descriptor = f" ({value_field})" if value_field else ""
            value = f"{cert_type} certification is supported{descriptor}."
        elif status == "NOT_SUPPORTED":
            value = f"{cert_type} certification evidence explicitly supports a negative determination."
        else:  # UNKNOWN, or any other status value -- never fabricate a negative
            value = f"{cert_type} certification status is unknown (insufficient evidence)."
        if note:
            value = f"{value} {note}"

        source = record.get("source", {})
        return Evidence(
            claim_type="certification",
            value=value,
            status=status,
            product_id=product_id,
            source_name=source.get("organization", BENCHMARK_SOURCE_NAME),
            source_type=source.get("source_type", "unknown"),
            source_reference=source.get("url"),
            tool_name=self.name,
            raw_data=record,
        )
