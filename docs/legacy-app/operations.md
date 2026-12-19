# Development And Operations Baseline

This is a Phase 1 runbook, not a production authorization.

## Settings Profiles

- `NEUROFUSE_ENV=local`: SQLite by default, console email, debug configurable.
- `NEUROFUSE_ENV=test`: in-memory SQLite, deterministic password hashing, quiet logging.
- `NEUROFUSE_ENV=production`: PostgreSQL, SMTP, HTTPS redirect, secure cookies, HSTS, and required secrets/hosts. Missing required variables stop startup.

## Deployment Sequence

1. Build from a reviewed commit with Python 3.10/3.11 and `pip install -e ".[ml]"` in the current source deployment layout.
2. Verify dependencies and model artifacts; run checks and tests.
3. Back up the database and media; record hashes and backup location.
4. Run `python manage.py migrate --plan`, inspect it, then `python manage.py migrate`.
5. Run one or more separate `python manage.py run_inference_worker` processes.
6. Start WSGI/ASGI behind a TLS reverse proxy and verify health, login, password reset, authorization, upload, and worker completion using synthetic data.

The repository does not yet include containers, IaC, a health endpoint, centralized secrets, object storage, monitoring, or an approved production topology. These remain deployment blockers.

## Dependency Pinning

`pyproject.toml` is the single source of truth; `requirements.txt` is only `-e .[ml]`.
Reconcile an environment with `pip install -e ".[ml]"` and confirm with
`python manage.py verify_model_artifacts`, which fails when the installed `xgboost`
does not match the version recorded for an artifact.

`reportlab` is a *base* dependency, not part of the `ml` extra: `core.views.report_pdf`
imports it to render the signed clinical report. The import is function-local, so a
missing install surfaces only as a 500 on `/reports/<id>/pdf/` at request time rather
than at startup -- `core.test_clinical_domain` now exercises that route so the gap
cannot reappear silently.

## Worker Recovery

`InferenceJob` is the durable source of truth. A worker claims queued/eligible failed jobs atomically. Failed work receives bounded retries and backoff; stale running jobs are requeued. Use `python manage.py run_inference_worker --once` for one claim during diagnosis.

The current timeout uses a thread inside the worker and cannot forcibly terminate native ML code. A process-isolated worker with hard memory/time limits is required before untrusted clinical uploads.

## Migration And Rollback

Before applying migration `0011`, query for duplicate pending/confirmed appointment slots; its uniqueness constraint will intentionally reject conflicting data. Resolve conflicts through an approved operational process.

Rollback procedure:

1. Stop web and workers from accepting writes.
2. Restore the pre-deployment database and media backup as one consistent set.
3. Deploy the previously recorded application/artifact version.
4. Verify artifact hashes, migration state, ownership isolation, and synthetic workflows.

Do not reverse a migration containing real clinical writes without a reviewed data migration and restore rehearsal. No automated backup/restore implementation exists yet.

## Incident Signals

Structured logs include request IDs; user-facing processing failures expose a matching error reference without exception details. Treat authorization failures, checksum mismatches, cross-user access reports, unexpected media URLs, repeated job exhaustion, and transcription disclosure as security/clinical incidents. A formal incident-response plan is still required.
