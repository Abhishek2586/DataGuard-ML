# Faculty demo — 8 minutes

1. Explain noisy labels, duplicated images and degraded images using 03_corruption_examples.png (evaluator-only examples).
2. Show the deterministic 5,000-image CIFAR-10 audit subset, stable IDs, separate clean validation and official test manifests.
3. Show truth isolation and the artifact validation report.
4. Open Evidence Explorer: trace one sample's image, observed label, OOF suggested label, exact group and neighbors.
5. Explain R=100(0.45L+0.25A+0.15D+0.15Q). Priority is a review queue ranking, not proof of error.
6. Show class retention and an exact copy excluded while its representative remains. REVIEW samples retain observed labels.
7. Show three saved CNN metrics and confusion matrices. State that these are preliminary one-seed results.
8. Explain remaining End-Sem work: CIFAR-10N, matched baselines, review/relabel/restore, rollback, custom imports and seeded experiments.

Before review: launch dashboard with Start-Demo.ps1. Use frozen artifacts; do not launch training live. If internet is unavailable, all demo artifacts and source images are already local.
