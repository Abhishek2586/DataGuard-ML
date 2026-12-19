# Faculty Demo Script — DataGuard ML (about 8 minutes)

## Before the demo

Start the app with `.\Start-DataGuard.ps1` and open **Home**. Use the already saved **Pizza Steak** analysis if time is short. If the ZIP is uploaded again, choose **Open Existing Dataset** when offered; this avoids waiting for a second validation run. Keep the Research & Validation pages for the second half of the demo.

## 1. Opening and problem statement — Home (0:00–0:50)

**Say:**

“Good morning. I’m presenting DataGuard ML, our image-dataset auditing and reversible-repair project. The problem we focused on is that a training dataset can contain wrong labels, duplicate images, unusual but valid examples, and image-quality problems such as blur. A simple approach would delete every suspicious image. That can also remove useful examples, so our system shows evidence, prioritizes review, and keeps the original data recoverable.”

“DataGuard is intended to support a human decision. Its warning score is a review priority, not a probability that an image is wrong.”

**Click:** **Upload Dataset** in the left sidebar.

## 2. Dataset import — Upload Dataset (0:50–1:35)

**Say:**

“For this product walkthrough I’m using the Pizza Steak ZIP. It contains two class folders, `pizza` and `steak`, with 2,000 images. The importer detects the folder labels and the split: 1,500 training images and 500 test images. We audit the training split by default and keep the test split separate.”

“Keeping a test set separate matters because it gives us an independent evaluation set. If we use test images to make detector decisions, the final evaluation can become biased.”

**Show:** the detected classes and split summary. If the app says a validated dataset already exists, select **Open Existing Dataset**. Otherwise review the interpretation and click **Validate Dataset**.

**Say:**

“This upload has no independent reference answers for which labels are truly wrong. So its audit flags are useful examples for review, but I will not report precision, recall, or model accuracy for this upload.”

## 3. Audit findings and technical evidence — Analyze Dataset (1:35–3:10)

**Click:** **Analyze Dataset** in the sidebar, or **Continue** if the page offers it.

**Say:**

“Here DataGuard groups evidence into duplicate images, suspicious labels, unusual images, and image quality. Each signal answers a different question.”

“An exact-duplicate check identifies repeated content so that one redundant copy can be excluded while a representative remains. For visual similarity, the system uses an image embedding. An embedding is a numeric feature vector that represents visual patterns in an image; cosine similarity compares the direction of two vectors to find visually similar samples.”

“Unusualness checks look for images that differ from the main visual patterns. The project uses dimensionality reduction and anomaly-detection methods such as PCA and Isolation Forest, along with clustering evidence. An anomaly is only an outlier relative to the dataset; it is not automatically a mistake. A rare image may be a valid and important example.”

"For label evidence, the system uses out-of-fold, or OOF, predictions. In cross-validation, the model predicts a held-out fold without training on those images. This gives a less biased check of whether an image’s observed label agrees with patterns learned from other samples. Duplicate families are kept together in folds so that an identical copy cannot leak into training while its twin is being evaluated. Cleanlab is a library that uses model-prediction patterns to help identify possible label issues; it adds a separate check where the dataset is large and compatible enough."

“Image-quality evidence checks issues such as blur and extreme brightness or darkness. The combined priority score gives more weight to label and anomaly evidence, with duplicate and quality evidence also contributing. The weights are engineering choices; the score helps order the review queue and is not calibrated confidence.”

**Show:** the findings cards and, if time permits, expand one technical-details section.

**Say:**

“These are candidates to inspect, not confirmed errors. In particular, unusualness and similarity need human interpretation.”

## 4. Review and reversible changes — Review & Clean (3:10–4:20)

**Click:** **Review & Clean**.

**Say:**

“This page separates safe exact-copy cleanup from uncertain cases. A duplicate can be removed from a new version when an identical representative remains. For an uncertain label, DataGuard presents the image, its current label, evidence, and a suggestion. The reviewer can keep it, quarantine it, or apply an allowed correction with a reason.”

“The system does not edit or delete the source image. A version is built from the original samples plus an immutable membership and label overlay. Decision events record what was decided and why. This gives us lineage: we can compare versions and roll back to the original state.”

“Rare-pattern protection is important here. An unusual image may represent a less common but valid visual mode, so the engine checks whether a proposed action would remove such a pattern. When evidence is uncertain or signals conflict, it can abstain and route the case to human review instead of forcing an automatic decision.”

**Show:** one review item and its evidence. Do not accept decisions for every sample just to make the demo appear complete.

## 5. Results and export — Results & Export (4:20–4:55)

**Click:** **Results & Export**.

**Say:**

“After review, this page provides the chosen dataset version, audit report, and repair evidence certificates. A certificate records the evidence and action for a sample. The export is a new dataset version; the original files remain preserved.”

## 6. Controlled research results — Research & Validation (4:55–6:45)

**Click:** **Research & Validation** under **Advanced**, then open **Final Benchmark**.

**Say:**

“The numbers here come from a separate controlled CIFAR-10 experiment. They are not results for the Pizza Steak upload. We intentionally introduced label changes, image degradation, and exact copies, while keeping evaluator truth separate from detector inputs.”

"The final protocol used 40,000 audit-source images, 5,000 detector-development images, 5,000 validation images, and the untouched official 10,000-image test set. Adding 2,000 exact-copy entries made 42,000 observed training entries. We compared six conditions using the same SmallCNN, meaning a compact convolutional neural network that learns visual patterns with filters; the same validation and test membership; 800 optimizer updates per run; and paired seeds 42, 123, and 777. An optimizer update is one step where the training algorithm adjusts model parameters to reduce its loss. Paired seeds means each condition uses the same seed values, which makes the comparison more consistent."

“Observed noisy data reached 57.48 percent mean test accuracy, with a sample standard deviation of 0.82 points. DataGuard automatic reached 59.32 percent, with a standard deviation of 1.88 points. Clean reference data reached 59.30 percent. The automatic condition was 1.84 percentage points above observed data in this protocol, but it was not shown to beat clean data.”

“Standard deviation describes how much the results varied across the three runs. These results are descriptive: three seeds, one dataset, and one compact architecture do not establish statistical significance or generalization to other datasets.”

“If asked about the earlier Mid-Sem run, I will report it honestly: its selected version scored 38.30 percent, below the original reference at 40.95 percent and the corrupted condition at 39.79 percent. That earlier run used a different dataset size and training budget, so it is not a controlled before-and-after comparison with the final End-Sem run.”

## 7. Predictive Safe-Repair research — Research & Validation tab (6:45–7:40)

**Click:** the **Predictive Safe-Repair** tab.

**Say:**

“This experiment evaluates the newer decision engine on the same 42,000-entry controlled benchmark. The engine considers KEEP, REMOVE, RELABEL, and QUARANTINE before changing a version. The simulator’s counterfactual forecasts are labeled simulated estimates; they are not measured CNN accuracy. The table here separates those estimates from actual downstream classifier results.”

"In the measured safety analysis, the engine made 3,578 automatic actions: 2,000 exact-copy removals and 1,578 relabels. Against evaluator truth, 96.56 percent of these actions were safe, and 3.44 percent were harmful. The engine retained all 373 benchmark-protected rare-pattern images and routed 8,590 uncertain cases to human review. The retained pool’s clean-label rate rose from 90.00 to 93.35 percent in this synthetic protocol. Clean-label rate means the share of retained images whose labels match evaluator truth."

“This is evaluator-assisted benchmark evidence, not a completed human-review pilot. We have not established that a real human review team would reach these same results.”

## 8. Close and limitations (7:40–8:00)

**Say:**

“To summarize, DataGuard combines multiple evidence signals, protects suspicious-but-valid examples, and creates reversible versions with human review for uncertain cases. Our measured results are promising within the stated CIFAR-10 protocol, but they are not proof of improvement across datasets. The app’s audit of a user upload has no known-answer accuracy unless independent labels are available. Thank you. I’m happy to explain the evidence pipeline, the evaluation split, or the rollback design.”

## Quick answers if faculty ask

- **What does precision mean?** Of the items flagged, the fraction that matched the benchmark’s evaluator definition of an issue.
- **What does recall mean?** Of the benchmark-known issues, the fraction the detector flagged.
- **What is an embedding?** A numeric representation of visual features used to compare images.
- **What is OOF?** A prediction for a sample from a model that did not train on that sample’s fold.
- **What is a paired-seed comparison?** Each method is run with the same seed values so variation from initialization is more comparable.
- **Is the priority score a probability?** No. It is a weighted review ranking, not calibrated correctness confidence.
- **Is the oracle-assisted result human reviewed?** No. It is an evaluator-assisted simulation and is reported separately.
- **Can we claim statistical significance?** No. The current study has three seeds, one benchmark dataset, and one downstream architecture.

## Demo operator notes

Use saved artifacts and screenshots; do not launch model training during the live presentation. If the ZIP is already validated, open the existing Pizza Steak dataset. The custom-upload flow is a product demonstration; the CIFAR-10 benchmark figures are a separate controlled research evaluation.
