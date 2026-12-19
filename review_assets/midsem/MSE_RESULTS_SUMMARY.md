# Mid-Sem measured results

Run `midsem_v1`. Base audit subset: 5,000; observed occurrences: 5,250; clean validation: 1,000; official test: 10,000.

| Condition | Train occurrences | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| original / seed 42 | 5000 | 0.4095 | 0.4274 | 0.4095 | 0.3989 |
| corrupted / seed 42 | 5250 | 0.3979 | 0.3938 | 0.3979 | 0.3733 |
| cleaned / seed 42 | 5000 | 0.3830 | 0.4084 | 0.3830 | 0.3549 |

Heuristic audit trust index: 70.12/100. This is not a probability that the dataset is safe.

Actions: `{"KEEP": 3503, "REVIEW": 1497, "DEDUPLICATE": 250}`.

Detector benchmark (evaluator only):

```json
{
  "label_flip": {
    "precision": 0.31553730321697465,
    "recall": 0.878095238095238,
    "average_precision": 0.7600460936799284,
    "injected_occurrences": 525,
    "flagged_occurrences": 1461
  },
  "exact_duplicate": {
    "precision": 0.5,
    "recall": 1.0,
    "average_precision": 0.5,
    "injected_occurrences": 250,
    "flagged_occurrences": 500
  },
  "degradation": {
    "precision": 1.0,
    "recall": 0.39097744360902253,
    "average_precision": 0.9851377269857053,
    "injected_occurrences": 266,
    "flagged_occurrences": 104
  },
  "duplicate_group_recovery": 1.0,
  "duplicate_precision_caveat": "Injection truth marks appended occurrences; detection flags both original and copied occurrences.",
  "priority_top_100_issue_fraction": 0.78
}
```

- One seed and five epochs provide preliminary subset evidence, not a final scientific result.
- The heuristic trust index and priority score are not calibrated probabilities.
- Near-neighbor similarity, anomaly, blur and label disagreement are evidence requiring review.
- The automatic cleaned version removes redundant exact copies only; suspected label issues remain unchanged.
- No guaranteed accuracy improvement. No CIFAR-10N, matched random-removal baseline, multi-user review or full rollback history in this milestone.
