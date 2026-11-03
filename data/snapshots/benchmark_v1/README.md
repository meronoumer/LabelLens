# LabelLens benchmark_v1

Drop this directory into:

    LabelLens/data/snapshots/benchmark_v1/

Recommended runtime behavior:
- `identify_product` reads `products.json`
- `get_ingredient_evidence` reads `ingredient_evidence.json`
- `get_certification_evidence` reads `certification_evidence.json`
- `get_recall_evidence` reads `recall_evidence.json`
- experiment harness reads `benchmark_cases.json`
- `manifest.json` records dataset version and semantics

This is intentionally a frozen research snapshot using real product/source data.
Synthetic fixture data can remain separately for unit tests.

IMPORTANT:
- `UNKNOWN` means insufficient evidence, not "no".
- Recall cases may require package/lot/UPC parameters.
- The Actor should continue choosing tools; runtime should not route by keywords.
