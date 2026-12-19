"""Database-backed inference queue with retry and stale-job recovery."""

import logging
from datetime import timedelta
from pathlib import Path

from django.conf import settings
from django.db import connection, transaction
from django.db.models import F
from django.utils import timezone

from core.ml.mri_predictor import run_prediction_and_save
from core.models import InferenceJob, MRICase, ModelRun

logger = logging.getLogger(__name__)


def _resolve_demo_fixture_scan_path(clinical_data):
    """Prefer an explicit, already-validated fixture_path (set when a demo
    patient's matched OASIS scan was auto-attached); fall back to the
    original single-folder demo_fixture lookup. Either way, re-check the
    result stays inside the repository's sandboxed preprocessed-data tree."""
    safe_roots = [(settings.REPO_ROOT / "data" / "data" / "preprocessed").resolve()]
    if clinical_data.get("input_mode") == "fusion_model":
        safe_roots.append(settings.MRI_FUSION_PROCESSED_DIR.resolve())
    fixture_path = clinical_data.get("fixture_path")
    candidate = Path(fixture_path) if fixture_path else (settings.MRI_DEMO_FIXTURE_DIR / clinical_data["fixture_name"])
    candidate = candidate.resolve()
    if not any(candidate.is_relative_to(root) for root in safe_roots):
        raise ValueError("Demo scan is outside the allowed preprocessed-data roots.")
    return str(candidate)


def enqueue_mri_prediction(case):
    job, _ = InferenceJob.objects.update_or_create(
        mri_case=case,
        defaults={
            "job_type": InferenceJob.JobType.MRI,
            "status": InferenceJob.Status.QUEUED,
            "attempts": 0,
            "max_attempts": settings.INFERENCE_JOB_MAX_ATTEMPTS,
            "available_at": timezone.now(),
            "started_at": None,
            "finished_at": None,
            "error_code": "",
            "error_message": "",
        },
    )
    if settings.INFERENCE_JOBS_EAGER:
        process_job(job.pk)
    return job


def claim_next_job():
    now = timezone.now()
    with transaction.atomic():
        queryset = InferenceJob.objects.filter(
            status__in=[InferenceJob.Status.QUEUED, InferenceJob.Status.FAILED],
            attempts__lt=F("max_attempts"),
            available_at__lte=now,
        ).order_by("available_at", "created_at")
        if connection.features.has_select_for_update:
            queryset = queryset.select_for_update(
                skip_locked=connection.features.has_select_for_update_skip_locked
            )
        job = queryset.first()
        if job is None:
            return None
        job.status = InferenceJob.Status.RUNNING
        job.attempts += 1
        job.started_at = now
        job.finished_at = None
        job.error_code = ""
        job.error_message = ""
        job.save(
            update_fields=[
                "status", "attempts", "started_at", "finished_at",
                "error_code", "error_message", "updated_at",
            ]
        )
        return job


def process_job(job_id):
    job = InferenceJob.objects.select_related("mri_case", "mri_case__model_run").get(pk=job_id)
    if job.status != InferenceJob.Status.RUNNING:
        job.status = InferenceJob.Status.RUNNING
        job.attempts += 1
        job.started_at = timezone.now()
        job.save(update_fields=["status", "attempts", "started_at", "updated_at"])

    case = job.mri_case
    model_run = getattr(case, "model_run", None)
    if model_run:
        model_run.status = ModelRun.Status.PROCESSING
        model_run.started_at = model_run.started_at or timezone.now()
        model_run.save(update_fields=["status", "started_at"])
    try:
        scan_path = case.scan_file.path
        if (case.clinical_data.get("input_mode") == "preprocessed_3d_fixture"
                or case.clinical_data.get("scan_input_mode") == "preprocessed_3d_fixture"):
            scan_path = _resolve_demo_fixture_scan_path(case.clinical_data)
        prediction = run_prediction_and_save(case.pk, scan_path, case.clinical_data)
        case.refresh_from_db(fields=["status"])
        if case.status != MRICase.Status.COMPLETE:
            raise RuntimeError("MRI processing did not produce a completed result")
        if model_run:
            case.refresh_from_db()
            model_run.status = ModelRun.Status.COMPLETE
            model_run.finished_at = timezone.now()
            model_run.quality_control = {
                "case_status": case.status,
                "assessment_level": case.assessment_level,
                "input_mode": case.clinical_data.get("input_mode", "legacy_raw"),
            }
            model_run.output_payload = {
                "assessment_level": case.assessment_level,
                "probabilities": case.probabilities,
                "pipeline": case.clinical_data.get("input_mode", "legacy_raw"),
            }
            if isinstance(prediction, dict) and prediction.get("model_name") == "Fusion Model":
                model_run.quality_control.update(prediction.get("quality_control", {}))
                model_run.output_payload.update({
                    key: prediction[key] for key in (
                        "model_name", "model_version", "checkpoint_sha256", "fusion_sha256", "transform_sha256",
                        "clinical_features_consumed", "mmse_included", "clinical_observed", "clinical_missing",
                    )
                })
                model_run.output_payload["pipeline"] = prediction["pipeline"]
                for key in ("decision_threshold", "threshold_objective"):
                    if key in prediction:
                        model_run.output_payload[key] = prediction[key]
            model_run.save(update_fields=[
                "status", "finished_at", "quality_control", "output_payload",
            ])
        job.status = InferenceJob.Status.SUCCEEDED
        job.finished_at = timezone.now()
        job.save(update_fields=["status", "finished_at", "updated_at"])
        return True
    except Exception:
        logger.exception("inference_job_failed job_id=%s case_id=%s", job.pk, case.pk)
        if model_run:
            model_run.status = ModelRun.Status.FAILED
            model_run.finished_at = timezone.now()
            model_run.error = "MRI processing failed. Review the worker logs and retry."
            model_run.save(update_fields=["status", "finished_at", "error"])
        job.status = InferenceJob.Status.FAILED
        job.error_code = "MRI_PROCESSING_FAILED"
        job.error_message = "MRI processing failed. Review the worker logs and retry."
        job.finished_at = timezone.now()
        if job.attempts < job.max_attempts:
            job.available_at = timezone.now() + timedelta(minutes=2 ** job.attempts)
        job.save(
            update_fields=[
                "status", "error_code", "error_message", "finished_at",
                "available_at", "updated_at",
            ]
        )
        return False


def recover_stale_jobs(max_age_minutes=20):
    cutoff = timezone.now() - timedelta(minutes=max_age_minutes)
    return InferenceJob.objects.filter(
        status=InferenceJob.Status.RUNNING,
        started_at__lt=cutoff,
        attempts__lt=F("max_attempts"),
    ).update(
        status=InferenceJob.Status.QUEUED,
        available_at=timezone.now(),
        error_code="WORKER_INTERRUPTED",
        error_message="The worker stopped before completing this job; it was requeued.",
    )
