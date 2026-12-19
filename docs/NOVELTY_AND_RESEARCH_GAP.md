# Novelty and Research Gap Analysis

## 1. Existing Dataset-Cleaning Approaches and Their Limitations

Conventional data-centric AI and automated dataset-cleaning pipelines typically follow a **detect-then-act** paradigm using static thresholds on one or two signals:

| Existing Approach | Mechanism | Key Limitations |
|---|---|---|
| **Confident Learning / Cleanlab-only filtering** | Uses out-of-fold predicted probabilities to rank and prune/relabel low self-confidence samples. | Does not distinguish rare valid intra-class sub-patterns from mislabeled samples; lacks pre-modification class-balance/diversity simulation; no explicit abstention risk model. |
| **Outlier / Anomaly Pruning (Isolation Forest, LOF, Distance-to-Centroid)** | Removes samples far from dense feature clusters. | Confuses rare legitimate visual modes (e.g., unusual viewpoints, lighting, minority subtypes) with corrupted data, harming minority-class recall and diversity. |
| **Perceptual / Exact Deduplication** | Removes duplicate hashes or near-neighbor pairs. | Blindly removing exact copies with conflicting labels silently discards label disputes; near-duplicate removal risks collapsing valid intra-class variations. |
| **Hard-Rule Heuristic Policies (e.g., DataGuard Mid-Sem baseline)** | Routes flagged items by priority score (`KEEP`, `REVIEW`, `DEDUPLICATE`, `QUARANTINE`). | Cannot predict downstream class-balance, diversity, or expected risk/benefit of alternative repair actions (`KEEP` vs `REMOVE` vs `RELABEL` vs `QUARANTINE`) before execution; does not perform uncertainty-gated high-confidence relabeling; lacks per-decision evidence certificates. |
| **Destructive In-Place Cleaning Scripts** | Overwrites folders or drops rows directly in place. | Irreversible if a cleaning threshold removes valid data; no audit trail or deterministic rollback. |

---

## 2. Proposed Mechanism: Predictive Safe-Repair Intelligence Engine

To address these limitations, this project introduces the **Predictive Safe-Repair Intelligence Engine** as an intermediate predictive decision layer between multi-signal auditing and reversible dataset versioning:

```text
Multi-Signal Audit Evidence + Embeddings + Grouped OOF Probabilities
        │
        ▼
[Rare Visual Pattern Analyzer] ──► Separates rare valid modes from cross-class flips
        │
        ▼
[Uncertainty & Action Risk Estimator] ──► Quantifies confidence, entropy, missing-signal penalty,
        │                                 and per-action (benefit, risk) for KEEP / REMOVE / RELABEL / QUARANTINE
        ▼
[Counterfactual Repair Simulator] ──► Forecasts class balance, sub-cluster diversity, rare retention,
        │                             and surrogate performance delta BEFORE modifying data
        ▼
[Uncertainty-Aware Decision Engine] ──► Auto-repairs only high-confidence low-risk cases;
        │                               protects rare patterns; explicitly abstains on ambiguity
        ▼
[Repair Evidence Certificates + Immutable Version Store] ──► JSON/CSV certificates + lossless rollback
```

---

## 3. How the Five Novel Features Work Together

1. **Feature A — Counterfactual Repair Simulator (`counterfactual_simulator.py`)**:
   Before touching any dataset version, simulates `KEEP`, `REMOVE`, `RELABEL`, and `QUARANTINE` at both single-image and dataset-scenario levels. Computes class-balance entropy, MiniBatchKMeans sub-cluster coverage, embedding dispersion, rare-pattern retention, safeguard violations, and surrogate predicted performance deltas (explicitly separated from measured CNN test accuracy).
2. **Feature B — Rare Visual Pattern Preservation (`rare_pattern_analyzer.py`)**:
   Uses intra-class $k$-NN cosine density, distance to class centroid, sub-cluster scarcity, and duplicate uniqueness, modulated by cross-class consensus disagreement. An image that is unusual within its class *without* strong cross-class consensus against its label receives a high `rare_pattern_score` and `rare_pattern_protected = True`, blocking automatic removal. Conversely, redundant byte-identical copies with a retained matching sibling receive near-zero protection so safe deduplication remains unobstructed.
3. **Feature C — Uncertainty-Aware Decision Engine (`repair_decision_engine.py`)**:
   Combines normalized OOF entropy, top-2 probability margin, neighbor consensus, missing-signal penalties, and rare-pattern risk. Automatic repair occurs only when `confidence_score >= auto_repair_confidence_min`, `predicted_risk <= auto_repair_risk_max`, and per-class exclusion budgets hold. Ambiguous, conflicting, or low-evidence cases trigger explicit abstention (`abstained = True`, `needs_human_review = True`), preserving the original image.
4. **Feature D — Repair Evidence Certificate (`repair_certificate.py`)**:
   Every suspicious/repaired sample receives a deterministic certificate recording original/suggested labels, multi-detector evidence, all 4 candidate action risk/benefit scores, rare-pattern preservation score, confidence/uncertainty, final decision, timestamp, dataset version, and restoration metadata, exportable to JSON and CSV.
5. **Feature E — Reversible Repair and Version Management (`versioning/store.py`)**:
   Enforces non-destructive overlays, explicit user confirmation before committing or restoring versions, before-and-after class/sample diffing (`compare_versions`), and 100% lossless rollback (`rollback_version`) to `observed_v0` or any prior snapshot.

---

## 4. Technical Differentiation in This Implementation

Compared to standard Cleanlab pruning, Isolation Forest filtering, and the earlier DataGuard ML heuristic router:
- **Action-conditional risk/benefit modeling across 4 distinct repair actions** (`KEEP`, `REMOVE`, `RELABEL`, `QUARANTINE`) rather than binary keep/drop ranking.
- **Explicit decoupling of rare-mode isolation from cross-class consensus contradiction**, avoiding false deletion of valid tail/rare sub-clusters while still catching confident label flips.
- **Pre-modification counterfactual simulation** exposing class-balance, diversity, and safeguard trade-offs to a human reviewer before committing a version.
- **Strict truth-isolation boundary**: all predictive repair modules operate strictly on observable artifacts (`validate_visible`), never accessing `evaluator_only` truth.
- **Self-contained, verifiable Repair Evidence Certificates** tied to immutable version hashes and rollback metadata.

---

## 5. Claims Requiring Prior-Art Verification (No Patentability Claim Made)

> [!IMPORTANT]
> This documentation does **not** claim that the Predictive Safe-Repair Intelligence Engine is globally unique or patentable. It describes an engineering and research implementation whose novelty boundaries require formal prior-art search before any IP filing.

Specifically, the following areas require structured prior-art investigation (e.g., across Google Patents, IEEE Xplore, ACM DL, NeurIPS/CVPR Data-Centric AI literature):
1. **Counterfactual pre-cleaning dataset impact simulation** vs. existing data valuation / influence-function / Shapley pruning simulators (e.g., Data Shapley, TracIn, Cleanlab Studio preview workflows).
2. **Rare-pattern preservation scoring via intra-class embedding density + cross-class disagreement modulation** vs. existing long-tail / sub-population-aware noise filtering methods (e.g., DivideMix variants, Fine-tuning with minority-class regularizers, Prototypical noise filters).
3. **Structured per-sample Repair Evidence Certificates** tied to immutable dataset version overlays vs. existing ML lineage/provenance systems (e.g., DVC, LakeFS, Datasheets for Datasets, MLflow artifact tracking).
4. **Combined human-in-the-loop abstention + multi-action risk thresholding** vs. existing active-learning and selective-classification dataset curation tools.

