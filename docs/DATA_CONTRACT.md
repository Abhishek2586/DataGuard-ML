# Data contracts and isolation

Every table joins by unique `sample_id`. A neutral CIFAR source ID encodes dataset split and occurrence index, never issue status. Appended occurrences use the same neutral namespace beyond the official training index range. Image references are repository-relative; decoded RGB shape and pixels determine the content hash.

Observable samples: `sample_id`, `source_index`, `observed_label`, `split`, `relative_path_or_source_ref`, `content_hash`. Audit samples are training occurrences only. Subset, validation and official test membership are saved separately. Detector modules cannot use evaluation labels or any reference, injection or corruption columns.

`data/evaluator_only/<run>_truth.parquet` stores benchmark answers. The generator writes it; only evaluation modules read it. Do not include it as evidence or training features.

Embeddings: N x 512 float32; `embedding_index.parquet` maps IDs to matrix rows and records extractor/transform hashes. Labels are not used for feature extraction. Duplicate families group by decoded hash before StratifiedGroupKFold. OOF records canonical p_class_0 through p_class_9; probabilities are finite, nonnegative and sum to one. Fold train/held-out membership is saved.

Evidence stores each signal and explanation code. Scores store L/A/D/Q and a version string. Missing signals are explicitly listed; available weights are renormalized, and no available signal yields NaN rather than an invented score.

Version v1 stores selected/excluded tables, decisions with reasons, empty label overlay, class retention and an immutable JSON manifest. REVIEW and KEEP remain selected. DEDUPLICATE requires a retained identical image with the same observed label and no conflict. Class losses above the cap defer automatic actions; human export exceeding the cap is blocked. Sources are never overwritten.

Model metrics are recomputable from saved official-test predictions. The CNN recipe, seed, validation data, test membership and training epochs match across conditions. The original-reference condition is evaluator code that uses CIFAR source labels, never detector input. Frozen demo artifacts include input/config hashes and the run manifest.
