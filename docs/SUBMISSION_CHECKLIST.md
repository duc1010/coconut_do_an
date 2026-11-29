# Final submission checklist

- [ ] Evaluator can access private GitHub main and authorized selected checkpoint files.
- [ ] Fill verified artifact links and SHA-256 in ARTIFACT_HANDOVER.md; share independent datasets and evaluation evidence as required.
- [ ] CI succeeds for submitted commit; verify local GPU and real MP4 smoke test on main.
- [ ] Verify actual Ground Truth CSV/JSON, folder labels, duplicate cases and galleries; report only measured results.
- [ ] Confirm report/slides against FPT template and teacher's original rubric; distinguish tested local deployment from deferred GHCR/CD, and planned improvements from implemented features.
- [ ] Keep original videos, datasets, checkpoints, database and branches; do not commit private/generated data.

The source cleanup intentionally retains the entire existing src/ and scripts/pipeline/ byte set so historical job fingerprints remain comparable. Isolated research files are copied, not imported by the product. Historical branches remain unchanged. Empty non-package entrypoint placeholders outside the hashed runtime were removed; empty Python package markers and hashed historical source files are retained. Old guides are archived rather than erased. The directory spelling fontend is retained for compatibility.
