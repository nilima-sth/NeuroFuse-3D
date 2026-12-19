import logging
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError

from django.conf import settings
from django.db import connection

logger = logging.getLogger(__name__)

BINARY_FUSION_VERSION = "fusion-binary-v1"
_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="mri-predict")

_CLASS_TO_CHOICE = {
    "Non-impaired": "non_impaired",
    "Impaired": "impaired",
}


def normalize_prediction_result(result: dict) -> tuple[str, dict]:
    """Return the Django choice and the display probabilities for a binary result."""
    return _CLASS_TO_CHOICE[result["predicted_class"]], dict(result["probabilities"])


def _predict_with_timeout(scan_path: str, clinical: dict, input_mode: str = "") -> dict:
    # The three-class models have been retired; only the binary Fusion Model can run.
    if input_mode != "fusion_model" or clinical.get("fusion_version") != BINARY_FUSION_VERSION:
        raise RuntimeError(
            "This case was created with a retired three-class model and cannot be run again. "
            "Upload the scan as a new case to use the binary Fusion Model."
        )

    from ml.mri.binary_fusion import predict_binary_fusion
    from ml.mri.shared import CLINICAL_COLUMN_MAP

    future = _EXECUTOR.submit(
        predict_binary_fusion, nii_path=scan_path,
        clinical={key: value for key, value in clinical.items() if key in CLINICAL_COLUMN_MAP},
        artifact_dir=settings.MRI_BINARY_ARTIFACT_DIR,
        processed_dir=settings.MRI_FUSION_PROCESSED_DIR,
        split_manifest=settings.MRI_FUSION_SPLIT_MANIFEST,
        work_dir=settings.MRI_FUSION_WORK_DIR,
        preprocessing_python=settings.MRI_FUSION_PREPROCESS_PYTHON,
        original_filename=clinical.get("original_filename", ""),
        demo_fixture=clinical.get("scan_input_mode") == "preprocessed_3d_fixture",
    )
    timeout = settings.MRI_FUSION_TIMEOUT_SECONDS
    try:
        return future.result(timeout=timeout)
    except FutureTimeoutError as exc:
        raise RuntimeError(f"MRI prediction exceeded {timeout}s timeout") from exc


def run_prediction_and_save(case_id: int, scan_path: str, clinical: dict) -> dict | None:
    """Run MRI inference for a queued case and persist its result.

    Re-fetch the case in this thread and close its database connection on exit.
    """
    from core.models import MRICase

    try:
        # Case provenance carries UI/fixture metadata; the adapter keeps only the
        # documented clinical feature columns.
        result = _predict_with_timeout(scan_path, clinical, input_mode=clinical.get("input_mode", ""))
        case = MRICase.objects.get(pk=case_id)
        case.status = MRICase.Status.COMPLETE
        case.assessment_level, case.probabilities = normalize_prediction_result(result)
        case.save(update_fields=["status", "assessment_level", "probabilities"])
        return result
    except Exception:
        logger.exception("MRI prediction failed for case %s", case_id)
        case = MRICase.objects.get(pk=case_id)
        case.status = MRICase.Status.FLAGGED
        case.save(update_fields=["status"])
    finally:
        connection.close()
