"""The get_recall_evidence tool."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from labellens.evidence.models import EVIDENCE_STATUS_FOUND, EVIDENCE_STATUS_NOT_FOUND, EVIDENCE_STATUS_UNKNOWN, Evidence
from labellens.tools.base import Tool, ToolResult
from labellens.tools.product import DEFAULT_FIXTURE_PATH, load_fixture_products
from labellens.tools.snapshot import DEFAULT_SNAPSHOT_DIR, load_snapshot_recall_evidence

SOURCE_NAME = "fixture_product_database"
SOURCE_TYPE = "product_database"

BENCHMARK_SOURCE_NAME = "benchmark_v1_snapshot"


class GetRecallEvidenceTool(Tool):
    """Fetch recall/safety-alert evidence for a product.

    Two data backends, selected by `backend`:
    - "fixture" (default): data/fixtures/products.json. Retrieval is
      dumb/complete: one Evidence per recall record on file, or a single
      explicit NOT_FOUND/UNKNOWN placeholder — never a bare empty list.
    - "benchmark_v1": data/snapshots/benchmark_v1/recall_evidence.json.
      Same "always informative" contract, plus five *optional* scoping
      keyword arguments (upc, lot, batch, package_type, status) a caller
      may supply when a record's `scope` distinguishes by package/lot/
      batch, or when asking specifically whether a recall is *currently*
      active (status="current") rather than whether one ever existed.
      These are additional arguments this one tool accepts, not routing:
      nothing here decides *whether* to call this tool or inspects the
      question text — the Actor still supplies (or omits) these the same
      way it supplies product_id. A mismatched/unconfirmed identifier
      resolves to UNKNOWN, never a fabricated NOT_SUPPORTED; the only
      case that produces an explicit negative is one the record itself
      states outright (an excluded package variant, or active: false
      when asked about current status).
    """

    name = "get_recall_evidence"
    description = (
        "Return recall Evidence for a product_id using fixture or benchmark_v1 data. In benchmark_v1, optional "
        "upc/lot/batch/package_type/status arguments narrow the lookup to a specific recall scope."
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

    def execute(
        self,
        product_id: str,
        upc: Optional[str] = None,
        lot: Optional[str] = None,
        batch: Optional[str] = None,
        package_type: Optional[str] = None,
        status: Optional[str] = None,
    ) -> ToolResult:
        if self.backend == "benchmark_v1":
            return self._execute_benchmark(
                product_id, upc=upc, lot=lot, batch=batch, package_type=package_type, status=status
            )
        return self._execute_fixture(product_id)

    def _execute_fixture(self, product_id: str) -> ToolResult:
        records = load_fixture_products(self.fixture_path)
        record = next((r for r in records if r["product_id"] == product_id), None)

        if record is None or not record.get("recalls_available", False):
            unknown = Evidence(
                claim_type="recall",
                value="Recall records are unavailable for this product.",
                status=EVIDENCE_STATUS_UNKNOWN,
                product_id=product_id,
                source_name=SOURCE_NAME,
                source_type=SOURCE_TYPE,
                source_reference=str(self.fixture_path),
                tool_name=self.name,
                raw_data=None,
            )
            return ToolResult(success=True, data={"evidence": [unknown.to_dict()]})

        recalls = record.get("recalls", [])
        if not recalls:
            not_found = Evidence(
                claim_type="recall",
                value="No recall found for this product in the available dataset.",
                status=EVIDENCE_STATUS_NOT_FOUND,
                product_id=product_id,
                source_name=SOURCE_NAME,
                source_type=SOURCE_TYPE,
                source_reference=str(self.fixture_path),
                tool_name=self.name,
                raw_data=None,
            )
            return ToolResult(success=True, data={"evidence": [not_found.to_dict()]})

        evidence_items: list[Evidence] = []
        for entry in recalls:
            date = entry.get("date")
            date_part = f" ({date})" if date else ""
            value = f"Recall {entry.get('recall_id', 'unknown')}: {entry.get('reason', 'no reason on file')}{date_part}."
            evidence_items.append(
                Evidence(
                    claim_type="recall",
                    value=value,
                    status=EVIDENCE_STATUS_FOUND,
                    product_id=product_id,
                    source_name=SOURCE_NAME,
                    source_type=SOURCE_TYPE,
                    source_reference=str(self.fixture_path),
                    tool_name=self.name,
                    raw_data=entry,
                )
            )

        return ToolResult(success=True, data={"evidence": [e.to_dict() for e in evidence_items]})

    def _execute_benchmark(
        self,
        product_id: str,
        *,
        upc: Optional[str],
        lot: Optional[str],
        batch: Optional[str],
        package_type: Optional[str],
        status: Optional[str],
    ) -> ToolResult:
        records = load_snapshot_recall_evidence(self.snapshot_dir)
        matches = [r for r in records if r["product_id"] == product_id]

        if not matches:
            unknown = Evidence(
                claim_type="recall",
                value="No recall evidence is available for this product in benchmark_v1.",
                status=EVIDENCE_STATUS_UNKNOWN,
                product_id=product_id,
                source_name=BENCHMARK_SOURCE_NAME,
                source_type="no_matching_record",
                source_reference=str(self.snapshot_dir / "recall_evidence.json"),
                tool_name=self.name,
                raw_data=None,
            )
            return ToolResult(success=True, data={"evidence": [unknown.to_dict()]})

        evidence_items = []
        for record in matches:
            evidence_status, value = _evaluate_recall_record(
                record, upc=upc, lot=lot, batch=batch, package_type=package_type, status_query=status
            )
            source = record.get("source", {})
            evidence_items.append(
                Evidence(
                    claim_type="recall",
                    value=value,
                    status=evidence_status,
                    product_id=product_id,
                    source_name=source.get("organization", BENCHMARK_SOURCE_NAME),
                    source_type=source.get("source_type", "unknown"),
                    source_reference=source.get("url"),
                    tool_name=self.name,
                    raw_data=record,
                )
            )

        return ToolResult(success=True, data={"evidence": [e.to_dict() for e in evidence_items]})


def _evaluate_recall_record(
    record: dict,
    *,
    upc: Optional[str],
    lot: Optional[str],
    batch: Optional[str],
    package_type: Optional[str],
    status_query: Optional[str],
) -> tuple[str, str]:
    """Return (evidence_status, value) for one recall record given optional scoping parameters.

    Only ever returns NOT_SUPPORTED when the record explicitly supports a
    negative (an excluded package/variant, or an explicit currently-
    inactive status when asked about current status). A mismatched or
    unconfirmed identifier (a upc/lot/batch not on record, or not among
    the recorded examples) resolves to UNKNOWN, never a fabricated
    NOT_SUPPORTED -- the dataset's example lists are illustrative, not
    exhaustive, so absence from them isn't proof of exclusion.
    """
    scope = record.get("scope", {})
    reason = record.get("reason", "an undisclosed reason")

    if package_type:
        excluded = [v.lower() for v in scope.get("excluded_variants", [])]
        if package_type.strip().lower() in excluded:
            return (
                "NOT_SUPPORTED",
                f"The '{package_type}' package/variant is explicitly excluded from this recall ({reason}).",
            )
        recorded_package_type = scope.get("package_type")
        if recorded_package_type and package_type.strip().lower() == recorded_package_type.strip().lower():
            return ("SUPPORTED", f"This package/variant is covered by the recall: {reason}.")

    if status_query and status_query.strip().lower() == "current":
        active = record.get("active")
        if active is True:
            return ("SUPPORTED", f"A recall for {reason} is currently active.")
        if active is False:
            return (
                "NOT_SUPPORTED",
                f"A recall for {reason} exists on record but is not currently active (historical).",
            )
        return ("UNKNOWN", "Current recall status could not be determined.")

    if batch:
        examples = [b.lower() for b in scope.get("example_affected_batch_labels", [])]
        if examples:
            if batch.strip().lower() in examples:
                return ("SUPPORTED", f"Batch '{batch}' is on record as affected by this recall: {reason}.")
            return ("UNKNOWN", f"Batch '{batch}' is not confirmed either way against the recorded example batches.")

    if lot:
        recorded_lot = scope.get("lot")
        if recorded_lot:
            if lot.strip().lower() == str(recorded_lot).strip().lower():
                return ("SUPPORTED", f"Lot '{lot}' is on record as affected by this recall: {reason}.")
            return ("UNKNOWN", f"Lot '{lot}' does not match the recorded lot and cannot be confirmed either way.")

    if upc:
        recorded_upc = scope.get("upc")
        if recorded_upc:
            if upc.strip() == str(recorded_upc).strip():
                return ("SUPPORTED", f"This UPC is covered by the recall: {reason}.")
            return ("UNKNOWN", "This UPC does not match the recorded UPC and cannot be confirmed either way.")

    # No disambiguating parameter applied (or none needed) -- report the record's own status verbatim.
    return (record.get("status", "UNKNOWN"), f"A recall was found on record: {reason}.")
