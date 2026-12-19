# Architecture

NeuroFuse-3D is a clinician and patient web application (Django) around a binary MRI + clinical
Fusion Model for Alzheimer's disease assessment. The project owner is Nilima Shrestha.

Labels are **Non-impaired (CDR = 0)** and **Impaired (CDR >= 0.5)**. Results are decision support and
need clinician review, a signed report and explicit release before a patient can see them.

## Components

```mermaid
flowchart LR
  subgraph Web["django_app/ (Django)"]
    UI[Clinician and patient pages]
    Jobs["services/jobs.py<br/>inference worker"]
    Pred["core/ml/mri_predictor.py"]
    DB[(Database)]
  end
  subgraph App["ml/ (application layer)"]
    BF["mri/binary_fusion.py<br/>load + verify + predict"]
    FP["mri/fusion_preprocessing.py"]
    Shared["mri/shared.py, fusion_contract.py"]
    Art["artifacts.py<br/>manifest hash checks"]
    Voice["voice/<br/>speech measurements"]
  end
  subgraph Research["src/mri/ (research)"]
    Prep["preprocessing/"]
    Train["training/"]
    Binary["binary/<br/>protocol, CV, evaluation"]
    Fusion["fusion/"]
  end
  subgraph Local["Local, not in Git"]
    Bundle["models/artifacts/binary_v1<br/>frozen model bundle"]
    Data["data/ (OASIS)"]
    WS["External training workspace"]
  end
  UI --> Jobs --> Pred --> BF
  BF --> FP --> Prep
  BF --> Art
  BF --> Bundle
  UI --> DB
  UI --> Voice
  Scripts["scripts/"] --> Binary
  Binary --> Train
  Binary --> Fusion
  Train --> Data
  Binary --> WS
```

## Inference data flow

```mermaid
sequenceDiagram
  participant C as Clinician
  participant W as Web app
  participant J as Job worker
  participant M as Binary Fusion Model
  C->>W: Upload scan and clinical values
  W->>J: Queue MRI case
  J->>M: Verify bundle hashes
  M->>M: Preprocess scan (skull strip, crop to 128^3)
  M->>M: 3 ResNet34 checkpoints, average MRI probability
  M->>M: XGBoost on MRI probability + clinical features incl. MMSE
  M-->>J: Probabilities, threshold 0.40094
  J-->>W: Save result and model run record
  C->>W: Review, sign report, release to patient
```

## Layers

- `django_app/`: the working Django project. Models are not split into new apps, to keep migrations and table names stable.
- `ml/`: thin application-facing inference and artifact layer.
- `src/mri/`: research implementation (preprocessing, training, binary protocol, fusion, evaluation).
- `scripts/`: entry points. `scripts/research/` holds one-off preprocessing experiments.
- `configs/`: versioned settings, including `model_manifest.json` (artifact hashes).
- `tests/`: research tests. Django tests live beside the app in `django_app/core/`.
- `models/`: local model artifacts, ignored by Git. See `models/README.md`.
- `docs/`: documentation. `docs/results/` holds shareable aggregate results, `docs/archive/` history.

## Safeguards that must not be weakened

- The frozen bundle is checked against pinned SHA-256 hashes every time it is loaded. Separately, `manage.py verify_model_artifacts` checks the registered files against `configs/model_manifest.json` on demand.
- The binary training protocol hash-locks its source files, so those files keep their paths and bytes. The training and
  evaluation workspace must be outside the repository.
- The one-time final test is enforced by an access ledger and cannot be reused for tuning.

## Data that stays out of Git

Scans, participant metadata, databases, uploads, checkpoints, virtual environments, `.env` files and generated outputs.
