# Testing and verification status

**Recorded local verification: 21 December 2026, after the old voice classifier was removed.** These results describe the existing local
environments and available artifacts.

## Checks independently rerun for the documentation update

| Check | Result | Environment |
| --- | --- | --- |
| Django system check | No issues | `.venv-django`, test profile |
| Migration consistency | No model changes detected by `makemigrations --check --dry-run` | `.venv-django`, test profile |
| Full Django suite | **221 ran: 221 passed, 0 skipped** | `.venv-django`, temporary test database |
| MRI and voice research suite | **97 passed, 3 skipped**; 13 subtests passed; 4 warnings | `.venv` |
| Binary unit suite | **19 ran, 19 passed** | `.venv-django` |
| Registered artifact verification | **7 registered artifacts verified** (the binary bundle) | Existing local installation |

The binary unit run overlaps the research test scope; do not add the counts together as if all
were distinct tests.

Compared with the 19 December record, the Django suite has 43 fewer tests. Tests for features that
no longer exist (the voice classifier and the removed assistant pages) and older non-binary checks
(retired voice-result history, memory-game nudges, old page-skin checks) were retired. The binary
model, scan upload and Speech measurement tests now live together in `django_app/core/model_tests/`.
The two earlier skips were the cohort-demo tests, so none remain.
The five legacy voice entries were removed from the artifact manifest, leaving the seven binary
entries. These runs used synthetic data and mocked inference; they did not use a browser or run a
real scan.

Expected permission-denial or invalid-upload messages in test logs are not failures when
the relevant assertions pass.

## Unit and integration tests

| Requirement | Current status |
| --- | --- |
| Unit and integration tests | Existing application and research suites passed in the local environments, with the package skips listed below. |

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
