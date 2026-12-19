# Testing and verification status

**Recorded local verification: 19 December 2026.** These results describe the existing local
environments and available artifacts.

## Checks independently rerun for the documentation update

| Check | Result | Environment |
| --- | --- | --- |
| Django system check | No issues | `.venv-django`, test profile |
| Migration consistency | No model changes detected by `makemigrations --check --dry-run` | `.venv-django`, test profile |
| Full Django suite | **264 ran: 262 passed, 2 skipped** | `.venv-django`, temporary test database |
| MRI and voice research suite | **97 passed, 3 skipped**; 13 subtests passed; 4 warnings | `.venv` |
| Binary unit suite | **19 ran, 19 passed** | `.venv-django` |
| Registered artifact verification | **12 registered artifacts verified** | Existing local installation |

The binary unit run overlaps the research test scope; do not add the counts together as if all
were distinct tests. Expected permission-denial or invalid-upload messages in test logs are not
failures when the relevant assertions pass.

## Unit and integration tests

| Requirement | Current status |
| --- | --- |
| Unit and integration tests | Existing application and research suites passed in the local environments, with the optional-data/package skips listed below. |

The Django run includes tests of individual rules and tests that exercise pages, forms, services,
and the test database together. The integration checks covered:

- Patient access restrictions on clinician pages.
- Synthetic MRI upload, validation, and creation of the case and processing job.
- Clinical autofill and editable clinical inputs.
- Signed-report requirements, clinician release, and patient report access.
- Appointment availability and patient/clinician navigation.
- Speech measurement and history workflows with synthetic inputs.

These workflow tests use temporary records and synthetic files, with model inference mocked where
appropriate.

### Reproduce the checks

Run from the repository root with the corresponding environments already installed:

```bash
NEUROFUSE_ENV=test .venv-django/bin/python django_app/manage.py check
NEUROFUSE_ENV=test .venv-django/bin/python django_app/manage.py makemigrations --check --dry-run
NEUROFUSE_ENV=test .venv-django/bin/python django_app/manage.py test core --noinput
PYTHONPATH=src:. .venv/bin/python -m pytest tests -q -rs
PYTHONPATH=src:. .venv-django/bin/python -m unittest discover -s tests/mri -t tests/mri -p 'test_binary_*.py'
NEUROFUSE_ENV=local .venv-django/bin/python django_app/manage.py verify_model_artifacts
```

## 4 warnings

The research run emitted four warnings: a PyTorch deprecation warning and warnings exercised by
non-finite/constant synthetic image cases. Warnings were recorded rather than counted as passes
or hidden. Review future warning changes when dependencies change.
