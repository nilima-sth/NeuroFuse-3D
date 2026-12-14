# NeuroFuse-3D
NeuroFuse-3D is a multimodal AI system for Alzheimer’s disease assessment that integrates 3D brain MRI image, structured clinical data, and from speech and voice recordings.

## Project layout

- `django_app/`: existing clinician and patient web application, including its original templates, static assets, database migrations, and tests.
- `ml/` and `configs/`: web inference adapters and model configuration. The legacy MRI path remains the default; the frozen 128³ R4 research model is available as an explicit preprocessed-input option.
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

When the frozen checkpoint exists at `data/processed/.training_runs/resnet34_r4_corrected_weighted_ce/best_checkpoint.pt`, the MRI upload form automatically routes exact 3D 128³ NIfTI inputs to the Research ResNet34 R4 adapter; the technical pipeline selector is not shown to clinicians. Other shapes and repository demo fixtures retain the standard application path. The adapter verifies checkpoint SHA-256 before loading it, but the web worker still does not run the research HD-BET/N4 preprocessing chain. Override the checkpoint location with `MRI_RESEARCH_128_CHECKPOINT`, or disable this local routing with `MRI_RESEARCH_128_ENABLED=0`.

## Checks

```bash
NEUROFUSE_ENV=test .venv-django/bin/python django_app/manage.py check
NEUROFUSE_ENV=test .venv-django/bin/python django_app/manage.py test core --noinput
```

The full Django suite passes with explicit skips for retired assistant behavior and restricted cohort data. See `docs/stage2-stabilization.md` for the classifications and remaining limits. The research pipeline retains its separate `requirements.txt` and virtual environment.
