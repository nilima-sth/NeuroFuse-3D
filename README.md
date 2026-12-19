# NeuroFuse-3D

**MRI and clinical assessment support in one clinician and patient application.**

NeuroFuse-3D brings together an MRI preprocessing and training pipeline,
a frozen MRI + clinical fusion model, and descriptive speech measurements. Clinicians can manage
assigned patient records, review assessment results, and sign reports before releasing results to patients.

The model predicts **CDR-defined impairment**. It is a research prototype for clinician review;
its output does not establish an Alzheimer's diagnosis.

## What the project delivers

| Part | Current capability |
| --- | --- |
| Clinician workspace | Assigned patient records, MRI submissions, clinical assessments, appointments, and reports |
| Patient workspace | Released reports, appointments, reminders, wellness records, games, and profile information |
| Stream 1: MRI + clinical | Three 3D ResNet34 checkpoints and an XGBoost fusion model; two output probabilities |
| Stream 2: speech | Recording duration, internal quiet intervals, and optional transcript word-rate measurements |
| Research workflow | Dataset alignment, MRI preprocessing/QC, subject-level cross-validation, and frozen-model evaluation |
| Release workflow | Clinician review, signed report, and explicit release before patient access to AI results |

Stream 2 does not currently provide a disease classifier. In future, the stream 2 will be useful as well. Earlier three-class MRI experiments and other research and features are historical; see the [application history](docs/archive/application-development-history.md).

## System at a glance

```mermaid
flowchart LR
    MRI["T1 MRI"] --> Prep["Preprocessing and QC"]
    Prep --> CNN["3 ResNet34 checkpoints"]
    CNN --> Average["Average MRI probability"]
    Clinical["Clinical measurements, including MMSE"] --> Fusion["XGBoost fusion"]
    Average --> Fusion
    Fusion --> Review["Clinician review and signed report"]
    Review --> Release["Explicit patient release"]
    Audio["Speech recording"] --> Speech["Separate descriptive measurements"]
    Speech --> Review
```

Speech measurements are reviewed separately; they are not inputs to the current MRI fusion model.
Read [Architecture.md](Architecture.md) for component responsibilities and data flows.

## Results

| Model | OASIS-3 development accuracy | Selected ADNI external accuracy |
| --- | ---: | ---: |
| MRI only | 65.58% | 64.95% |
| Clinical only | 81.07% | 78.87% |
| MRI + clinical fusion | 80.36% | 79.90% |

Development estimates use **801 participants**, five outer folds, and three repeats. They are
cross-validation estimates, not training accuracy. The external evaluation used **194 QC-approved
ADNI participants**, with the model and thresholds frozen before scoring. Seven clinical features
were unavailable in ADNI, so its clinical and fusion results represent partial-feature transfer.

Fusion sensitivity/specificity on ADNI were **73.20% / 86.60%**. Its 95% accuracy interval was
**74.23–85.05%**. Clinical-only performance was similar; these comparisons do not establish an
incremental clinical benefit from MRI.

- [Development protocol and full metrics](docs/results/binary-development-evaluation.md)
- [External evaluation, confusion matrices, and limitations](docs/results/binary-external-evaluation.md)

## Project organization

```
NeuroFuse-3D/
├── README.md                             # Project overview, setup, usage, and results
├── Architecture.md                       # System components and data-flow diagrams
├── pyproject.toml                        # Python package metadata and tool configuration
├── requirements.txt                      # MRI research and preprocessing dependencies
├── requirements-django.txt               # Django application and inference dependencies
├── run.sh                                # Starts the local web server and MRI worker
├── .gitignore                            # Excludes private data and generated files
│
├── django_app/                           # Clinician and patient web application
│   ├── manage.py                         # Django management commands
│   ├── mindful_curator/                  # Project configuration, main URLs, and server entry points
│   │   └── settings/                     # Local, test, and production settings
│   ├── core/                             # Application models, views, forms, permissions, and tests
│   │   ├── migrations/                   # Versioned database schema changes
│   │   ├── services/                     # Patient workflows, inference jobs, and report services
│   │   ├── ml/                           # Connects Django MRI jobs to the fusion model
│   │   └── management/commands/          # Worker, demo setup, and artifact verification commands
│   ├── templates/                        # HTML pages and reusable interface components
│   ├── static/                           # CSS, JavaScript, icons, and interface images
│   └── .env.example                      # Configuration template without real credentials
│
├── src/
│   └── mri/                              # MRI preparation, training, fusion, and evaluation
│       ├── dataset/                      # Scan discovery and MRI-to-clinical matching
│       ├── preprocessing/                # Brain extraction, correction, cropping, and quality checks
│       ├── training/                     # Dataset loaders and participant-level splits
│       ├── binary/                       # ResNet34 training, cross-validation, and frozen evaluation
│       └── fusion/                       # Clinical matching and feature preprocessing
│
├── ml/                                   # Application inference and existing speech modules
│   ├── artifacts.py                      # Model manifest and integrity verification
│   ├── mri/                              # Binary fusion inference and scan preparation adapters
│   └── voice/                            # Speech measurements, research, and legacy screening modules
│
├── configs/                              # Versioned pipeline configuration
│   ├── mri_preprocessing.yaml            # MRI preprocessing and QC parameters
│   ├── mri_binary.yaml                   # Binary development protocol and training settings
│   └── model_manifest.json               # Expected model files, checksums, and runtime requirements
│
├── scripts/                              # Dataset, preprocessing, training, and speech entry points
│   └── research/                         # Crop-size and bounding-box investigation scripts
│
├── models/
│   ├── README.md                         # Model bundle installation and verification instructions
│   └── artifacts/                        # Local trained models; contents excluded from Git
│       └── binary_v1/                    # Frozen CNN checkpoints, XGBoost, and preprocessing metadata
│
├── tests/                                # Research tests; Django tests are inside django_app/core/
│   ├── mri/                              # Dataset, preprocessing, training, and evaluation tests
│   └── voice/                            # Synthetic audio and speech measurement tests
│
├── docs/
│   ├── README.md                         # Documentation index and recommended reading order
│   ├── phase1_mri_preprocessing.md       # Dataset preparation and preprocessing methods
│   ├── stream2-biomarker-feasibility.md  # Speech methods, demonstration, and limitations
│   ├── voice-code-map.md                 # Responsibilities of the speech modules
│   ├── testing.md                        # Test results, skipped checks, and verification limits
│   ├── results/                          # Development and external evaluation reports
│   │   └── figures/                      # Fusion confusion matrix in PNG and SVG formats
│   ├── reference/                        # Aggregate clinical-table exploration
│   └── archive/                          # Two summaries of earlier model and application work
│
├── data/                                 # Private local datasets and metadata; excluded from Git
│   ├── raw/                              # Raw MRI intake and source archives
│   ├── processed/                        # Prepared scans, QC metadata, and local research outputs
│   ├── manifests/                        # Participant/scan manifests and split records
│   ├── source_metadata/                  # Restricted source clinical tables
│   └── reference/                        # Private reference tables used for local clinical autofill
├── mri_data_original/                    # Existing original MRI collection; excluded from Git
└── outputs/                              # Generated local outputs; excluded from Git
```

Local datasets and model artifacts are shown for context; they are not supplied by a Git clone.
Binary training and final evaluation outputs use an external workspace.
See the [documentation guide](docs/README.md) for details.

## Local setup

Use Python **3.10–3.12**. Run the following from the repository root.
```bash
python3 -m venv .venv-django
.venv-django/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.13.0+cpu' 'torchvision==0.28.0+cpu'
.venv-django/bin/python -m pip install -r requirements-django.txt
cp django_app/.env.example django_app/.env
NEUROFUSE_ENV=local .venv-django/bin/python django_app/manage.py migrate
NEUROFUSE_ENV=local .venv-django/bin/python django_app/manage.py createsuperuser
./run.sh
```

For a separate research environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/run_mri_binary.py --help
```

## Using the application

1. Sign in as an approved clinician or an administrator with appropriate access.
2. Open **Patients**, create or select an assigned patient, and submit an MRI with clinical inputs.
3. Review the queued case after the worker finishes. Inspect both probabilities and clinical context.
4. Write and sign the clinician report, then explicitly release the result when appropriate.
5. Use a separate browser profile or private session to demonstrate the linked patient account.
6. Open **Speech measurements** from a patient record for the separate speech workflow.

## Checks and reproducibility

```bash
NEUROFUSE_ENV=test .venv-django/bin/python django_app/manage.py check
NEUROFUSE_ENV=test .venv-django/bin/python django_app/manage.py test core --noinput
PYTHONPATH=src:. .venv/bin/python -m pytest tests -q -rs
PYTHONPATH=src:. .venv-django/bin/python -m unittest discover -s tests/mri -t tests/mri -p 'test_binary_*.py'
NEUROFUSE_ENV=local .venv-django/bin/python django_app/manage.py verify_model_artifacts
```
Read [docs/testing.md](docs/testing.md)
