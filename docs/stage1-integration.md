# Stage-one Django integration (2026-10-29)

The application was copied from an earlier standalone copy of the application into this repository. The source repository was left untouched. Its working tree already had 41 status entries; this repository already had untracked MRI training work on `feature/platform`. No branch was merged, no commit was made, and the MRI research files were not overwritten.

## Layout and scope

- `django_app/`: the original Django project, including `core`, settings, templates, static assets, migrations, management commands, and tests. The copied `core`, templates, and static trees match the source tree.
- `ml/` and `configs/`: the original web application's inference and configuration modules. The old MRI predictor remains wired to the web app.
- `src/mri/`, `scripts/`, `tests/mri/`, and existing training YAML files: the fellowship MRI pipeline, retained in place.
- `pyproject.toml` and `requirements-django.txt`: pinned web and legacy inference dependencies. The root `requirements.txt` remains the research dependency list. `run.sh` and `run.bat` prefer the dedicated `.venv-django` environment.
- `docs/legacy-app/`: operational, architecture, and user documentation copied from the application. Historical audit reports containing participant identifiers were deliberately omitted from this repository; they remain in the old project.

Local model binaries were copied to ignored paths under `ml/` and verified against `configs/model_manifest.json`. They are available on this laptop but are excluded from Git. Data sets, medical images, uploads, credentials, source `.env`, and the old SQLite database were not copied. The new `django_app/db.sqlite3` is a fresh, ignored local database.

## Verification

- Dedicated Python environment: `pip check` passed. CPU PyTorch 2.13.0, torchvision 0.28.0, MONAI 1.6.0, transformers 5.15.0, and the pinned Django dependencies are installed.
- `manage.py check`: passed under both local and test settings.
- `makemigrations --check --dry-run`: no model changes detected.
- `manage.py migrate` on the fresh local SQLite database: all migrations applied.
- `verify_model_artifacts`: all nine declared artifacts passed checksum verification.
- Focused Django tests covering MRI upload/autofill, patient reports/appointments, and clinical domain: 23 passed.
- Fellowship MRI tests: 99 passed, with five subtests and four warnings.
- Synthetic Django Client flow on the fresh local database: login form rendered, clinician login redirected to the dashboard, dashboard rendered, patient list/new/detail rendered, patient creation redirected to detail, and MRI upload form rendered. Synthetic records were rolled back.
- `./run.sh` launched the server and worker. Actual localhost HTTP GETs to `/` and `/login/` returned 200. The processes were stopped after verification.

The full legacy Django suite is not green: 235 tests ran, with 32 errors and four failures. Most errors reference previously removed clinical/memory assistant routes; the old project's own audit recorded 31 such errors in its earlier 222-test baseline. An additional cohort demo error and one cohort assertion depend on demo data that was intentionally excluded. The remaining failures expect older doctor-directory and patient-navigation behavior. These failures also occur when testing the copied app with the old environment and are outside the stage-one integration changes. The old code and UI were retained rather than altering behavior to satisfy stale tests.

## Remaining limits

The page checks used rendered responses and localhost HTTP, not a manual visual browser review. Real MRI inference, a complete MRI upload and worker completion, and clinical data flows were not exercised; those need approved test data and a separate validation step. The ignored model binaries must be stored and transferred securely before another clone can run model-backed inference. Do not commit them or the local database.

See the repository `README.md` for exact local setup and run commands.
