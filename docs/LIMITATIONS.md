# Mid-Sem limitations

The points below describe the frozen Mid-Sem milestone. Later End-Sem and custom-upload capabilities are summarized after this list; the historical run is unchanged.

- One seed, 5,000 base images and five CNN epochs yield preliminary subset results.
- Frozen ImageNet ResNet-18 features involve domain mismatch with CIFAR-10.
- Logistic regression and Cleanlab evidence can be wrong; predictions are suggestions for review.
- Blur thresholds and heuristic weights are development defaults, not calibrated estimates.
- Near-neighbor similarity and anomaly are not deletion criteria by themselves.
- Conservative cleaning excludes redundant exact copies; suspected label errors remain selected. No guaranteed performance gain is claimed.
- Duplicate detector flags every group member, while injection truth flags appended copies only; raw duplicate precision therefore has a documented mismatch.
- REVIEW retains samples. No automatic relabeling, multi-user authentication, full rollback history or CIFAR-10N is implemented.
- Copies share immutable image references instead of duplicating bytes. Frozen artifacts still require this repository's local source images.
- Offline dashboard review is supported after a full measured run. First-time regeneration requires internet and CPU time.

## Current custom-upload limits

- Uploaded image datasets, including unlabeled collections, receive exact-byte duplicate and image-quality checks. When feasible, a frozen ResNet-18 feature pass supports cosine neighbors, PCA/Isolation Forest unusualness and visual context. Grouped out-of-fold logistic-regression/Cleanlab label evidence applies only to a sufficient labeled subset. The audit manifest records each check as available, unavailable or failed.
- Very small, one-class, severely imbalanced or duplicate-dominated datasets may not support reliable grouped cross-validation. A missing label or anomaly component is omitted from the review-priority weight denominator, not treated as numerical zero. Priority is a heuristic inspection order, not a probability.
- The importer validates images at upload time. Later file corruption can make feature extraction fail; completed exact-copy and quality evidence remains available. There is no independent correct-answer label set for an upload, so classifier accuracy or detector precision/recall/F1 cannot be inferred from it.
- Only byte-identical, same-label redundant copies can be removed automatically, and the version store enforces retained representative and per-class safeguards. Similarity, unusualness and label suggestions require human judgment. The app does not automatically relabel.
- The Streamlit installation accepts up to 200 MB per uploaded file; smart ZIP inspection caps archives at 25,000 files and 512 MiB expanded data, while validation limits selected images to 32 MiB each and 40 million pixels per image. The importer supports image-classification labels, not segmentation masks or object-detection boxes; it does not invent labels for unlabeled images. A large audit or export can take substantial time and memory. Processing is synchronous. The local app has no user accounts, isolated multi-user drafts, background jobs or automatic retention/deletion policy. See [smart import behavior](SMART_DATASET_IMPORT.md).
