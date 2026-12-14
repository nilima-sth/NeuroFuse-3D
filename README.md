# NeuroFuse-3D
NeuroFuse-3D is a multimodal AI system for Alzheimer’s disease assessment that integrates 3D brain MRI image, structured clinical data, and from speech and voice recordings.

## Project layout

- `django_app/`: existing clinician and patient web application, including its original templates, static assets, database migrations, and tests.
- `ml/` and `configs/`: web inference adapters and model configuration. The local MRI page uses the frozen binary Fusion Model; older adapters remain available for historical cases.
- `src/mri/`, `scripts/`, and `tests/mri/`: the newer MRI research and training pipeline.
- `docs/legacy-app/`: documentation carried over with the web application.

## Run the Django application locally

Use Python 3.10–3.12. From the repository root:

```bash
python3 -m venv .venv-django
.venv-django/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.13.0+cpu' 'torchvision==0.28.0+cpu'
.venv-django/bin/python -m pip install -r requirements-django.txt
NEUROFUSE_ENV=local .venv-django/bin/python django_app/manage.py migrate
NEUROFUSE_ENV=local .venv-django/bin/python django_app/manage.py createsuperuser
./run.sh
```

Open `http://127.0.0.1:8000/`. `run.sh` uses `.venv-django` when present and starts the web server and inference worker; set `PYTHON_EXE` to choose another interpreter. The local profile uses a SQLite database at `django_app/db.sqlite3` and a development-only secret key. For explicit local values, copy `django_app/.env.example` to `django_app/.env`; Django loads this ignored file. Do not put real credentials or patient data in the repository.

The default launcher enables MRI demo mode. Real model inference requires the separately stored, ignored model artifacts listed in `configs/model_manifest.json`; check them with `NEUROFUSE_ENV=local .venv-django/bin/python django_app/manage.py verify_model_artifacts`. See `docs/legacy-app/operations.md` for the old application's operational details.

The local MRI page uses the binary **Fusion Model**: three scratch-trained 128³ ResNet34 checkpoints, averaged MRI probability, and XGBoost with clinical measurements including MMSE. Set `MRI_BINARY_ARTIFACT_DIR` to the frozen bundle directory, or place a local link at `ml/mri/final_models/binary_v1`. The bundle must contain the pinned `model.json`, `thresholds.json`, `preprocessor.json`, `fusion.ubj`, and three CNN checkpoints. Weights remain outside Git.

New MRI cases display **Non-impaired (CDR = 0)** and **Impaired (CDR ≥ 0.5)** probabilities. The classification uses the frozen validation F1 threshold (40.0942% Impaired probability), rather than an automatic 50% cutoff. Raw scans use the existing preprocessing worker; verified preprocessed scans can be reused. Historical three-class cases retain their original model identity and labels. Results require clinician review, a signed report and explicit release before patient access.

## Checks

```bash
NEUROFUSE_ENV=test .venv-django/bin/python django_app/manage.py check
NEUROFUSE_ENV=test .venv-django/bin/python django_app/manage.py test core --noinput
```

The full Django suite passes with explicit skips for retired assistant behavior and restricted cohort data. See `docs/stage2-stabilization.md` for the classifications and remaining limits. The research pipeline retains its separate `requirements.txt` and virtual environment.
