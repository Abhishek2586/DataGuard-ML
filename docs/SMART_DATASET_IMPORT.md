# Smart dataset import

The **My Dataset** page accepts one image ZIP as its only required input. It inspects the archive first, suggests a title from its filename (or a useful single wrapper folder), and shows a proposed interpretation before saving. The user can edit the title, choose a split or label source, inspect class counts and sample paths, then select **Validate Dataset**. Validation copies only the selected images to `data/imported/`; it does not run the learned audit. **Run Data Check** is a separate action.

## Supported structures

| ZIP layout | Interpretation |
| --- | --- |
| `cat/a.jpg`, `dog/b.jpg` | Class names from confident sibling class folders; no CSV needed. |
| `train/cat/a.jpg`, `val/dog/b.jpg`, `test/001.jpg` | Split folders; training is selected by default, and an unlabeled test split is allowed. |
| `training/images/a.jpg` with `training.csv` | Embedded CSV paths and labels matched to selected images. |
| `images/a.jpg` with `labels.csv` or `metadata.csv` | Embedded image-path and label columns detected from headers and matching references. |
| `001.jpg`, `002.jpg` with no labels | Unlabeled image collection. |
| Any supported image ZIP plus separately uploaded CSV/TSV | Explicit external label source; useful as a fallback or override. |

A single wrapper directory is stripped for structure detection. Common `train`, `training`, `train_set`, `training_set`, `val`, `valid`, `validation`, `validation_set`, `dev`, `test`, `testing`, `test_set`, `evaluation` and `eval` folders are recognized case-insensitively. The UI audits one selected split at a time; it does not merge validation/test into the training audit. The selected split is recorded in the source manifest and samples. For small archives, identical image bytes across different splits are reported as possible leakage, without changing either split. The cross-split scan is skipped above 2,000 images or 64 MiB of image bytes and is labeled accordingly.

CSV/TSV discovery scores plausible files by recognized path/label headers and references to real images; a `predictions.csv` without a label column is not accepted as ground-truth labels. Common path fields such as `filename`, `image_file`, `file_path` and `relative_path`, label fields such as `label`, `class`, `category` and `target`, and `split`/`subset`/`partition`/`set` are recognized. Unrecognized path or label headers can be mapped in the UI. Paths must resolve unambiguously to images in the ZIP; basename-only guesses are not made. Duplicate or missing references fail validation. Labels are stored exactly as supplied. Numeric labels remain numeric strings when no trustworthy class-name mapping exists.

## Choosing labels safely

The default automatic mode uses confident class folders and usable embedded CSV annotations. If both describe an image differently, import stops until the user explicitly selects the authoritative folder or CSV source. External CSV labels are chosen explicitly when uploaded; if both external and embedded files exist, the UI warns and asks which source to use. Structural folders such as `images`, `originals`, `resized`, `augmented`, `masks` and `annotations` are not silently treated as classes. Ambiguous folder layouts require an explicit choice: folders as classes, a CSV, or unlabeled images. A probable image/mask, YOLO or COCO archive is blocked from classification interpretation unless the user confirms that a separate classification mapping exists.

If some images lack labels, the default is to keep **all** images for duplicate, similarity, unusualness and quality checks and restrict label consistency to the labeled subset. The user can instead select labeled images only. The preview shows exact labeled/unlabeled counts. Without any labels, label consistency is unavailable, but the non-label checks can still run. Learned checks depend on frozen ResNet-18 weights and enough samples; grouped out-of-fold label consistency needs at least two classes and three independent exact-copy groups per class and may still be unavailable if valid folds cannot be formed. The Data Check page records actual availability and reasons. Imported uploads have no evaluator truth, so no custom precision, recall, F1 or classifier accuracy is claimed.

## Validation and saved interpretation

ZIP inspection rejects traversal or absolute paths, symlink entries, normalized duplicate paths, excessive entry counts or expansion, and suspicious compression ratios. It ignores common hidden/system junk. Streamlit accepts at most 200 MB per uploaded file; inspection caps an archive at 25,000 files and 512 MiB expanded data. The atomic importer verifies the actual image decode, limits selected images to 32 MiB each and 40 million pixels, and refuses path collisions. PNG, JPG/JPEG, WebP and BMP are supported. A failed validation leaves no accepted dataset. Unsupported archive files are not copied into the canonical dataset.

`dataset_manifest.json` records the human title, source ZIP name, detected structure, wrapper, splits, selected split, label source, counts, cross-split copy evidence and the partial-label choice. `samples.parquet` contains stable IDs derived from dataset ID, relative path and content hash; it retains the selected split and stores unlabeled images with a dedicated internal sentinel. The audit report includes this import interpretation and each check's availability. Exports package selected images under ID-based `images/` paths, `labels.csv` with effective labels (blank for unlabeled images), the version manifest and audit report. They do **not** recreate the original class-folder tree; the CSV is the export's label authority, including after review relabels.

## Current limits

This is a local, synchronous image-classification importer, not an object-detection or segmentation auditor. It does not generate missing labels, infer semantic class names from pixels, or automatically merge case variants such as `Dog` and `dog`. It audits only the chosen split; a combined multi-split audit is intentionally unavailable to preserve separation. CSV decoding supports UTF-8 (including BOM) and a Windows-1252 fallback; unusual encodings need conversion. Very large audits and ZIP packaging can be memory- and time-intensive. Custom findings are review evidence, not confirmed errors.
