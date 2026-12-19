# MRI + clinical fusion: final external evaluation

**Result:** MRI + clinical fusion achieved **79.90% accuracy** on **194 quality-approved ADNI
participants**, with **73.20% sensitivity** and **86.60% specificity**.


## Cohort and fixed procedure

| Step | participants | Decision |
| --- | ---: | --- |
| Downloaded and Model-ready participants | **194** | **97 Non-impaired and 97 Impaired** |

## Fusion model performance

The primary model combines MRI with clinical measurements, including MMSE. Positive class:
**Impaired (CDR ≥ 0.5)**. Negative class: **Non-impaired (CDR = 0)**.

| Metric | Fusion result | Meaning |
| --- | ---: | --- |
| Accuracy | **79.90%** | 155 of 194 participants classified correctly |
| Precision | **84.52%** | 71 of 84 participants classified Impaired had the Impaired reference label |
| Recall / sensitivity | **73.20%** | 71 of 97 Impaired participants correctly identified |
| Specificity | **86.60%** | 84 of 97 Non-impaired participants correctly identified |
| F1 | **0.785** | Balance of precision and recall at the frozen threshold |
| ROC AUC | **0.856** | Ranking performance across possible thresholds |
| Accuracy, 95% interval | **74.23–85.05%** | Participant-bootstrap uncertainty for this selected cohort |
| ROC AUC, 95% interval | **0.800–0.904** | Participant-bootstrap uncertainty for the AUC |

## Fusion confusion matrix

![MRI and clinical fusion confusion matrix on ADNI: actual Non-impaired, 84 predicted Non-impaired and 13 predicted Impaired; actual Impaired, 26 predicted Non-impaired and 71 predicted Impaired.](figures/fusion-adni-confusion-matrix.png)

*Figure 1. Fusion confusion matrix on the external ADNI cohort (n = 194).*

| Actual reference class ↓ / Predicted class → | Non-impaired | Impaired | Row total |
| --- | ---: | ---: | ---: |
| Non-impaired (CDR = 0) | **84** | 13 | 97 |
| Impaired (CDR ≥ 0.5) | 26 | **71** | 97 |
| Column total | 110 | 84 | **194** |

- **84 true negatives:** Non-impaired participants correctly classified Non-impaired.
- **71 true positives:** Impaired participants correctly classified Impaired.
- **13 false positives:** Non-impaired participants classified Impaired.
- **26 false negatives:** Impaired participants classified Non-impaired.

There were **155 correct and 39 incorrect classifications**. The false negatives are an important
limitation: the model missed 26 of the 97 Impaired participants. A model probability alone must
not determine the clinical conclusion; clinician review and assessment remain necessary.

The figure was generated from the existing aggregate confusion counts. No participant records,
new inference, or repeated ADNI evaluation were used to create it. An editable vector version is
available as [SVG](figures/fusion-adni-confusion-matrix.svg).
