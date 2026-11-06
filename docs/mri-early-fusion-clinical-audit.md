# MRI Early-Fusion Clinical Alignment Audit

## Decision

The first controlled early-fusion experiment will use the MRI representation
plus demographic and family-history features only. Cognitive-test features are
not approved for the primary experiment because causal, same-day-or-earlier
coverage is too sparse.

No fusion model was trained during the data audit itself. The bounded follow-up
sanity run described below used only training and validation rows. Test
outcomes were not used for feature selection or fusion-model selection.

## Data contract

The fusion manifest preserves the existing subject-level MRI split exactly:

| Split | Records | Subjects |
|---|---:|---:|
| Train | 561 | 561 |
| Validation | 120 | 120 |
| Test | 120 | 120 |

Subject overlap between splits: **none**.

The generated row-level manifest remains local and ignored at:
`data/processed/fusion/mri_clinical_fusion_manifest.csv`.

Training code must use the separate local development manifest at
`data/processed/fusion/mri_clinical_fusion_development.csv`. It contains only
the 561 training and 120 validation records; test clinical rows are absent.

## Approved primary features

The demographics-first experiment may use:

- age at the selected assessment visit;
- sex;
- education years;
- APOE genotype code;
- paternal dementia-history code;
- maternal dementia-history code.

Categorical source codes must receive explicit categorical encoders. They must
not be standardized as though their numeric codes were continuous magnitudes.

Training-split missingness is low enough for a controlled baseline:

| Feature | Missing / 561 | Missing fraction |
|---|---:|---:|
| Age at visit | 0 | 0.0% |
| Sex | 0 | 0.0% |
| Education years | 1 | 0.2% |
| APOE | 6 | 1.1% |
| Paternal dementia history | 50 | 8.9% |
| Maternal dementia history | 31 | 5.5% |

Imputation, scaling, category vocabularies, and missingness indicators must be
fitted using training records only and then applied unchanged to validation.

## Hard leakage exclusions

The manifest builder fails closed if target-derived or direct diagnosis fields
enter the feature contract. Excluded fields include:

- `CDRTOT` and `CDRSUM`;
- CDR domain ratings such as memory, orientation, judgment, communication,
  home/hobbies, and personal care;
- diagnosis codes and diagnosis text;
- direct dementia/MCI/Alzheimer indicators.

The generated manifest contains none of these forbidden inputs.

## Temporal audit

Clinical visits are eligible only when recorded on or before the selected CDR
assessment date and no more than 180 days earlier. Future values are excluded.

Diagnosis-form matching is adequate for an exploratory feature: 767/801 rows
match, almost all on the same day. It is not part of the primary demographic
baseline.

Cognitive-test matching is not adequate for the primary fusion experiment:

- 158/801 rows have a same-day-or-earlier cognitive visit;
- 643/801 rows have no eligible cognitive visit;
- 601 rows had a future cognitive candidate that was deliberately excluded;
- common cognitive features are missing in roughly 80–84% of training rows
  under the causal policy.

MMSE is available from the selected CDR form for 799/801 records, but it is
outcome-proximal. It belongs only in a separately declared cognitive-enhanced
ablation and must not be used to claim that imaging alone improved.

## Duplicate handling

The cognitive source contains six duplicate subject/day groups. Approved
feature values agree within all six groups, so they can be collapsed safely.
The builder refuses to continue if a future source introduces conflicting
values in a duplicate group.

## Local generated artifacts

- Fusion manifest SHA-256:
  `052d1e5cd76b66f71f43250df42aeae41aea04fc2988eca8263da557cd2a185a`
- Development-only manifest SHA-256:
  `46c246292e0a1fa3ec0d32db4336ad4803c3d4f47ba636a236493e2dfc8bf0d5`
- Aggregate audit SHA-256:
  `0af751edf9641ff8fec695ba4170c1d29a5b9fd17409f7d3e5cda6d73c9da50a`

The hashes describe the current local generated files. Source metadata,
participant identifiers, MRI paths, and row-level clinical values are excluded
from Git.

## Bounded frozen-backbone sanity result

The guarded two-epoch run completed on the development-only manifest. It used
the selected R4 epoch-12 ResNet34 as a deterministic frozen 512-value MRI
encoder. Only the 40,659-parameter projection, demographic MLP, and fusion head
were trained. The demographic preprocessor was fitted on all 561 training rows
and produced 27 encoded inputs; it was then applied unchanged to validation.

| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy | Validation macro-F1 | Validation macro ROC-AUC |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.9771 | 56.3% | 1.0356 | 56.7% | **0.4637** | 0.6594 |
| 2 | 0.8934 | 59.5% | 1.0332 | 55.8% | 0.4589 | 0.6788 |

Epoch 1 was selected by validation macro-F1. The selected MRI-only R4 baseline
reached validation macro-F1 0.5604, so this first demographics fusion head did
not improve the primary validation metric. It must not replace R4 or be
presented as a performance gain.

The run constructed train and validation datasets/loaders only. It did not
construct a test dataset or test loader, and its recorded test-access count is
zero. Local checkpoints and reports remain ignored under
`data/processed/.training_runs/early_fusion_demographics_sanity/`.

## Next research gate

Do not tune repeatedly against the same validation set without defining a
bounded experiment plan. The next step is error analysis using aggregate
training/validation results, followed by a predeclared comparison such as a
demographics-only control and a parameter-matched MRI-only frozen-head control.
Do not add sparse cognitive fields to the primary model simply to chase the
current validation score.

The existing held-out MRI test result must not be used to choose fusion
features, architecture, or hyperparameters. A final early-fusion claim requires
a new external or otherwise untouched evaluation cohort.
