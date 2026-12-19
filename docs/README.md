# Documentation guide

This guide explains what to read for the project and which documents are historical.

## Recommended reading order

| Order | Document | Question it answers |
| ---: | --- | --- |
| 1 | [Project README](../README.md) | What does the project do, and how can I run it? |
| 2 | [Architecture](../Architecture.md) | How do the application, model runtime, and research workflow fit together? |
| 3 | [MRI preparation](phase1_mri_preprocessing.md) | How did raw MRI scans become model-ready? |
| 4 | [Binary development evaluation](results/binary-development-evaluation.md) | How were the models developed and compared on OASIS-3? |
| 5 | [Binary external evaluation](results/binary-external-evaluation.md) | How did the final model perform on selected ADNI data? |
| 6 | [Speech measurements](stream2-biomarker-feasibility.md) | What does Stream 2 measure, and how can I demonstrate it? |
| 7 | [Testing](testing.md) | What checks passed, what skipped, and what is still unverified? |

## Terms used in these documents

| Term | Meaning in this project |
| --- | --- |
| Clinical input | A recorded measurement or patient characteristic supplied alongside MRI |
| Preprocessing | Steps that prepare a scan for the model |
| QC | Quality checks that decide whether a prepared scan is acceptable |
| Checkpoint / artifact | A saved trained model or its associated configuration |
| Cross-validation | Repeatedly fitting on some participants and evaluating on different participants |
| Out-of-fold probability | A prediction from a model that did not fit that participant |
| Frozen model | A fixed model, feature transform, and thresholds preserved before final evaluation |
| External evaluation | Scoring the frozen model on a separately selected dataset |
| Clinician release | Explicit permission for a reviewed result to become visible to the patient |

## Guides for maintainers

- [Model artifacts](../models/README.md): local bundle contents, configuration, and integrity checks.
- [Speech code map](voice-code-map.md): current measurement, legacy screening, and research modules.
- [Clinical data exploration](reference/exploration_report.md): aggregate structure and missingness of source tables.

The exploration tables contain repeated visits. Their row counts must not be presented as the
801 unique participants used in binary development.

## Historical records

Earlier work is consolidated into two documents:

| Document | What it preserves |
| --- | --- |
| [Model experiment history](archive/model-experiment-history.md) | Legacy models, the three-class ResNet/DenseNet experiments, early/late fusion, timing experiments, and reasons those results differ from the current model |
| [Application development history](archive/application-development-history.md) | Django ownership and account design, integration, stabilization, reports, retired features, and historical operational limits |

Historical test counts and model scores belong to the stage described. Use the current guides
above for the active binary fusion system. The summaries preserve the former filenames in source
registers; obsolete commands, personal identifiers, and private machine paths are omitted.
