# Testing Baseline

Status: Phase 1, 2026-08-22.

## Standard Checks

From the repository root:

```powershell
python -m pip install -e ".[ml,dev]"
$env:NEUROFUSE_ENV = "test"
python django_app/manage.py check
python django_app/manage.py makemigrations --check --dry-run
python -m coverage run django_app/manage.py test core --noinput
python -m coverage report
python -m ruff check django_app configs ml
python -m bandit -r django_app/core configs ml/artifacts.py ml/mri/inference.py ml/voice -x django_app/core/tests.py,django_app/core/test_phase1.py,django_app/core/test_factories.py,django_app/core/migrations,ml/voice/models.py,ml/voice/train_ensemble.py,ml/voice/train_fusion.py,ml/voice/finetune_model.py
python -m pip_audit -r requirements.txt
```

The test profile is self-contained: it uses in-memory SQLite, locmem email, deterministic password hashing, and non-eager inference jobs. `ALLOWED_HOSTS` does not need command-line overrides.

The current whole-`core` line coverage is 76%, with a 70% regression gate. The Phase 1 roadmap target of 85% risk-focused coverage is not yet met; worker command loops, MRI execution failures, and the older memory assistant are the largest remaining gaps.

## Covered Risk Areas

- Public/protected route boundaries, doctor approval, patient/doctor role enforcement, safe login redirects, POST-only logout, and password reset.
- Per-user and per-clinician record isolation for patients, MRI, voice, appointments, wellness, reminders, notes, alerts, chat, and game results.
- Doctor-selected patient ownership on voice/MRI forms, upload bounds/header validation, future/past date rejection, and slot conflicts.
- Private MRI downloads, path scoping, authenticated status polling, and legacy rows without files.
- Durable inference job enqueue, claim, completion, failure/retry, and stale-job recovery behavior with model execution mocked in unit tests.
- Model output persistence, result ordering, model/feature compatibility checks, and artifact checksum failures.
- Template rendering, navigation resolution, CSRF presence, security headers, and responsive shell markup.

## Route Coverage Regressions

Two defects reached the branch because no test issued a request to the affected route:
a template missing `{% load static %}`, and `report_pdf` importing an undeclared
`reportlab`. Both are function-local or render-time failures that `manage.py check`
cannot see, and both left the suite green.

When adding a view, add a request-level test for it, and assert the response's real
contract rather than only its status: `/reports/<id>/pdf/` checks `Content-Type` and the
`%PDF-` magic bytes, plus a negative test that another clinician gets 404 -- not 403, so
the response does not confirm the id exists.

## Explicitly Not Exercised By Unit Tests

- HD-BET, full N4/preprocessing, GPU execution, and end-to-end inference on a clinically representative MRI.
- Live external transcription services.
- Browser accessibility, visual regression, load/soak, process crashes, database restore, and PostgreSQL concurrency behavior.
- Medical correctness, calibration, subgroup performance, scanner/language shift, or clinical usability.

The removed lifestyle questionnaire/model is not an active feature and has no skipped tests. Its old 35-field test payload remains only in private historical helper methods pending deletion from the monolithic legacy test module; it is not a supported product contract.

## CI

`.github/workflows/quality.yml` runs supported Python versions on Windows and Linux. Historical research/training scripts listed in `pyproject.toml` are excluded from the runtime lint gate until they are either archived or brought under supported packaging; active Django, inference, artifact, and voice runtime modules remain gated.

The native XGBoost voice artifacts are committed and covered by the manifest. Large MRI binaries remain externally provisioned. A CI runner without those MRI files can run unit tests because model execution is mocked, but `verify_model_artifacts` is a deployment/image-build gate and requires every manifest file.
