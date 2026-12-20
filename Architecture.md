# NeuroFuse-3D architecture

NeuroFuse-3D combines a Django clinician/patient application with an MRI + clinical inference
service and a separate descriptive speech workflow. The same repository contains the code used
to prepare data, train models, and evaluate the frozen model.

## Component responsibilities

| Component | Responsibility | Main location |
| --- | --- | --- |
| Web interface | HTML pages, forms, navigation, and clinician/patient workflows | `django_app/templates/`, `django_app/static/` |
| Application domain | Patient records, roles, appointments, assessments, reports, and release state | `django_app/core/` |
| Inference queue | Persist work, claim jobs, track attempts/status, and save results | `django_app/core/services/jobs.py` |
| Django MRI adapter | Dispatch the current binary model and normalize its result for storage | `django_app/core/ml/mri_predictor.py` |
| Model runtime | Verify/load frozen artifacts, prepare scans, average CNN probabilities, and fuse inputs | `ml/mri/` |
| MRI research | Dataset alignment, preprocessing/QC, cross-validation, and final evaluation | `src/mri/` |
| Speech measurements | Validate audio, calculate descriptive quantities, and save measurement history | `ml/voice/biomarkers.py`, `django_app/core/services/voice_biomarkers.py` |
| Configuration | Django profiles, research YAML, and artifact manifest | `django_app/mindful_curator/settings/`, `configs/` |

`ml/voice/` now holds only the Speech measurement calculations (`biomarkers.py`) and the ADReSS
feasibility analysis used by a research script (`adress_feasibility.py`). The older voice classifier
and its training code were removed; they remain available in Git history before that removal.

## System architecture

![NeuroFuse-3D system architecture](docs/diagrams/system-architecture.svg)

[Diagram source](docs/diagrams/system-architecture.mmd)

## Sequence diagrams

### Stream 1: MRI + clinical fusion

![Sequence diagram for MRI upload, background processing, clinician review, and patient report release.](docs/diagrams/stream1-sequence.svg)

[Diagram source](docs/diagrams/stream1-sequence.mmd)

### Stream 2: Speech measurements

![Sequence diagram for a clinician uploading audio, receiving speech measurements, and viewing saved history.](docs/diagrams/stream2-sequence.svg)

Stream 2 saves descriptive measurements, not the audio or transcript. It does not classify disease
or feed into the MRI fusion result.

## [Preprocessing and runtime environments](docs/phase1_mri_preprocessing.md)

## Data and storage

| Data | Where it came from | Where it is stored |
| --- | --- | --- |
| Development MRI and clinical data | OASIS-3 | Local `data/` folder |
| Final evaluation data | ADNI | Separate folder outside the project |
| Patient records | Entered through the application | Application database |
| Speech recordings | Uploaded by a clinician | Only the measurements are saved |
| Trained models | Training process | Local `models/` folder |
| Evaluation reports | Saved experiment results | `docs/results/` |

## Access and reproducibility

Approved clinicians work with assigned records; superuser administration has broader privileges.
Patient access to AI outputs requires the review/signature/release workflow.
