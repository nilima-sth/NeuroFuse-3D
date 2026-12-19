# NeuroFuse-3D

A multimodal decision-support system for Alzheimer's disease assessment. It combines 3D brain MRI,
structured clinical measurements and descriptive speech measurements in a clinician and patient web application.

Project owner: Nilima Shrestha.

## Overview

The current model is a binary **Fusion Model** that separates **Non-impaired (CDR = 0)** from
**Impaired (CDR >= 0.5)**:

- three 3D ResNet34 networks, trained from scratch on 128x128x128 scans, whose probabilities are averaged;
- an XGBoost model that combines that MRI probability with clinical measurements including MMSE;
- a decision threshold of 0.40094, frozen from validation data rather than a default 50% cutoff.

Results are decision support only. They need clinician review, a signed report and explicit release before a patient sees them.

## Project status

- Binary MRI + clinical Fusion Model: frozen, externally evaluated once (see Results).
- Django clinician and patient application: working, including the review, sign-off and release workflow.
- Speech: descriptive measurements only. There is no deployed speech classifier and no diagnostic accuracy is claimed.
- The earlier three-class work is retired and archived in `docs/archive/`.

## Architecture

See [Architecture.md](Architecture.md) for the component and data-flow diagrams.

- `django_app/`: Django application (models, views, templates, migrations, tests)
- `ml/`: application-facing inference and artifact verification (`ml/mri/`, `ml/voice/`)
- `src/mri/`: MRI research code (preprocessing, training, binary protocol, fusion, evaluation)
- `scripts/`: command-line entry points; `scripts/research/` holds one-off preprocessing experiments
- `configs/`: versioned settings and the model artifact manifest
- `models/`: local model artifacts (ignored by Git); see `models/README.md`
- `tests/`: research tests; Django tests are in `django_app/core/`
- `docs/`: documentation; `docs/results/` shareable aggregate results; `docs/voice-code-map.md` speech code map
- `docs/archive/` and `docs/legacy-app/`: historical material about retired features. It does not describe the current system (see the notice in `docs/legacy-app/README.md`)

## Setup

Use Python 3.10-3.12. From the repository root:

```bash
python3 -m venv .venv-django
.venv-django/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.13.0+cpu' 'torchvision==0.28.0+cpu'
.venv-django/bin/python -m pip install -r requirements-django.txt
NEUROFUSE_ENV=local .venv-django/bin/python django_app/manage.py migrate
NEUROFUSE_ENV=local .venv-django/bin/python django_app/manage.py createsuperuser
```

The research pipeline (`src/mri`, `scripts`, `tests`) uses a separate environment with `requirements.txt`.
Optionally copy `django_app/.env.example` to `django_app/.env` for local values. Never commit real credentials or patient data.

## Usage

```bash
./run.sh
```

Open `http://127.0.0.1:8000/`. `run.sh` starts the web server and the inference worker. Set `PYTHON_EXE` to choose another interpreter.

Binary MRI training and evaluation:

```bash
python scripts/run_mri_binary.py --help
```

The protocol requires an output workspace **outside** the repository and rejects one inside it.

## Tests

```bash
NEUROFUSE_ENV=test .venv-django/bin/python django_app/manage.py check
NEUROFUSE_ENV=test .venv-django/bin/python django_app/manage.py test core --noinput
NEUROFUSE_ENV=local .venv-django/bin/python django_app/manage.py verify_model_artifacts
PYTHONPATH=src:. .venv/bin/python -m pytest tests -q
```

The XGBoost binary tests need the pinned Django environment:

```bash
PYTHONPATH=src:. .venv-django/bin/python -m unittest discover -s tests/mri -t tests/mri -p 'test_binary_*.py'
```

Tests use synthetic data. A few tests skip when restricted data or optional packages are unavailable.

## Data access

Development data (OASIS scans and participant metadata) is restricted. It is stored locally under `data/` and
`mri_data_original/`, is ignored by Git, and must not be committed, copied into documentation or shared.
Access must be requested from the data provider. The speech dataset is also not included, and its training
workflow is not runnable without it.

## Model artifact requirements

The frozen binary bundle is not stored in Git. Place it at `models/artifacts/binary_v1/` (or set
`MRI_BINARY_ARTIFACT_DIR`). It must contain `model.json`, `thresholds.json`, `preprocessor.json`, `fusion.ubj`
and `cnn_0.pt`, `cnn_1.pt`, `cnn_2.pt`. The application verifies exact SHA-256 hashes before loading and refuses
a modified file. Full details are in `models/README.md`. Model bytes must never be edited.

## Results

External evaluation on 194 ADNI participants (one-time, locked): fusion ROC AUC 0.856 and accuracy 79.9%;
clinical-only ROC AUC 0.858; MRI-only ROC AUC 0.758. The fusion model performs about as well as clinical
data alone, so MMSE and the other clinical inputs carry most of the signal. Details, intervals and caveats are in
[docs/results/binary-external-evaluation.md](docs/results/binary-external-evaluation.md).

## Limitations

- Retrospective CDR-defined impairment, not a clinical diagnosis or prospective validation.
- Clinical and fusion results on ADNI used partial features (7 of 17 clinical inputs were missing).
- One external cohort, class-balanced, so accuracy is not a deployment estimate.
- MRI adds little beyond clinical measurements in current results.
- Speech output is descriptive and has no validated diagnostic threshold.

## Contribution workflow

The fellowship workflow uses `develop` as the integration branch.

1. Branch from the latest `develop` for each piece of work, for example `feature/<short-name>`.
2. Make small, focused commits with a clear one-line message.
3. Run the checks in the Tests section and include or update tests for what you changed.
4. Open a pull request into `develop` and ask for a review. Someone other than the author reviews and merges it; do not merge your own pull request.
5. Do not push directly to `main` or `develop`. Changes reach `main` only through a separately reviewed pull request.
6. Keep the files in a training workspace's hash lock (`src/mri/binary/*.py`, `scripts/run_mri_binary.py`,
   `configs/mri_binary.yaml`, parts of `src/mri/training/` and `src/mri/fusion/`) unchanged unless a new protocol is intended.
7. Do not commit data, scans, audio, databases, `.env` files, checkpoints or participant-level predictions.
