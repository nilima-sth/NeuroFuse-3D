# MRI ResNet34 R4 Final Evaluation

## Status

The ResNet34 R4 checkpoint was selected using validation macro-F1 and frozen
before the held-out test split was opened. The test split was evaluated once.
The local evaluator refuses to run again while its final report exists.

This is a research result, not clinical validation or a diagnostic claim.

## Frozen artifacts

- Experiment: `resnet34_r4_corrected_weighted_ce`
- Selected checkpoint epoch: 12
- Selection rule: maximum validation macro-F1
- Test metrics used for model selection: no
- Configuration SHA-256:
  `590a91badae0aa3c163c6543471857760c1ee95e5b618fd7a6d3fac4ebf7a947`
- Split-manifest SHA-256:
  `f3637f57435a231fc55881a8623cdf7c2b96e203ec8aedae60c4e0383cc9a593`
- Checkpoint SHA-256:
  `29530c6497dca25f5c3bee59a198a32daf3de453f948cd62f6ab9a8a25bf49a4`

The checkpoint and raw run reports stay outside Git under
`data/processed/.training_runs/`.

## Selection metrics

The selected epoch recorded:

| Metric | Value |
|---|---:|
| Training accuracy | 0.5918 |
| Validation accuracy | 0.6667 |
| Validation macro-F1 | 0.5604 |
| Validation macro ROC-AUC | 0.7209 |

Training accuracy is measured in training mode with augmentation, while
validation is deterministic, so the two values are not directly interchangeable.

## One-time held-out test result

The deterministic test loader evaluated all 120 expected scans exactly once.

| Metric | Value |
|---|---:|
| Accuracy | 0.6250 |
| Macro precision | 0.5430 |
| Macro recall | 0.5091 |
| Macro-F1 | 0.5181 |
| Macro ROC-AUC | 0.7238 |

Per-class results:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Non-Demented | 0.7333 | 0.8209 | 0.7746 | 67 |
| Early Impairment | 0.4412 | 0.4286 | 0.4348 | 35 |
| Dementia | 0.4545 | 0.2778 | 0.3448 | 18 |

Confusion matrix, with rows as true classes and columns as predicted classes in
the order Non-Demented, Early Impairment, Dementia:

```text
[[55, 12, 0],
 [14, 15, 6],
 [ 6,  7, 5]]
```

## Interpretation and limits

- Non-Demented performance is substantially stronger than the two impaired
  classes.
- Only 5 of 18 Dementia-class scans were correctly classified.
- The test cohort is small, especially for the Dementia class.
- No confidence interval or external-site validation is available.
- Future early-fusion development must use training and validation data only.
  This result must not be used for fusion hyperparameter selection.
- A final early-fusion claim requires a predeclared evaluation on a new external
  or otherwise untouched cohort.

## Reproduction guard

The evaluator is `scripts/evaluate_mri_resnet34_r4_test.py`. It verifies the
configuration, split, checkpoint, class mapping, and validation-only selection
before constructing a test loader. It writes a local frozen-selection record and
final report, then refuses repeated evaluation.
