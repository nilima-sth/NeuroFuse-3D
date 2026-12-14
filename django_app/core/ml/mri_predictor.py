import logging
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError

from django.conf import settings
from django.db import connection

logger = logging.getLogger(__name__)

SYNC_TIMEOUT_SECONDS = 120
ASYNC_TIMEOUT_SECONDS = 900
_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="mri-predict")

_CLASS_TO_CHOICE = {
    "Non-impaired": "non_impaired",
    "Impaired": "impaired",
    "Non_Demented": "non_demented",
    "Early_Impairment": "early_impairment",
    # The frozen legacy artifact uses this historical class name. Its training
    # target contains every CDR >= 1 case, including mild dementia, so the
    # application normalizes it at the inference boundary instead of changing
    # the checkpoint contract.
    "Moderate_Severe": "dementia",
    "Dementia": "dementia",
}

_PROBABILITY_LABELS = {
    "Non_Demented": "Non_Demented",
    "Early_Impairment": "Early_Impairment",
    "Moderate_Severe": "Dementia",
    "Dementia": "Dementia",
}


def normalize_prediction_result(result: dict) -> tuple[str, dict]:
    """Return the Django choice and corrected display probability labels."""
    predicted_class = result["predicted_class"]
    assessment_level = _CLASS_TO_CHOICE[predicted_class]
    probabilities = {
        _PROBABILITY_LABELS.get(label, label): value
        for label, value in result["probabilities"].items()
    }
    return assessment_level, probabilities


def should_run_async() -> bool:
    import torch

    return not torch.cuda.is_available()


def _predict_with_timeout(scan_path: str, clinical: dict, input_mode: str = "") -> dict:
    if input_mode == "fusion_model":
        from ml.mri.fusion_contract import CLINICAL_COLUMN_MAP
        from ml.mri.fusion_inference import predict_fusion

        binary = clinical.get("fusion_version") == "fusion-binary-v1"
        if binary:
            from ml.mri.binary_fusion import predict_binary_fusion
        artifact_options = ({"artifact_dir": settings.MRI_BINARY_ARTIFACT_DIR} if binary else {
            "artifact_dir": settings.MRI_FUSION_ARTIFACT_DIR,
            "checkpoint_path": settings.MRI_RESEARCH_128_CHECKPOINT,
            "expected_sha256": settings.MRI_RESEARCH_128_CHECKPOINT_SHA256,
        })

        future = _EXECUTOR.submit(
            predict_binary_fusion if binary else predict_fusion, nii_path=scan_path,
            clinical={key: value for key, value in clinical.items() if key in CLINICAL_COLUMN_MAP},
            **artifact_options,
            processed_dir=settings.MRI_FUSION_PROCESSED_DIR,
            split_manifest=settings.MRI_FUSION_SPLIT_MANIFEST,
            work_dir=settings.MRI_FUSION_WORK_DIR,
            preprocessing_python=settings.MRI_FUSION_PREPROCESS_PYTHON,
            original_filename=clinical.get("original_filename", ""),
            demo_fixture=clinical.get("scan_input_mode") == "preprocessed_3d_fixture",
        )
    elif input_mode == "research_preprocessed_128":
        from ml.mri.research_inference import predict_preprocessed_128

        future = _EXECUTOR.submit(
            predict_preprocessed_128,
            nii_path=scan_path,
            checkpoint_path=settings.MRI_RESEARCH_128_CHECKPOINT,
            expected_sha256=settings.MRI_RESEARCH_128_CHECKPOINT_SHA256,
        )
    else:
        from ml.mri.inference import predict, predict_preprocessed

        predictor = predict_preprocessed if input_mode == "preprocessed_3d_fixture" else predict
        future = _EXECUTOR.submit(predictor, nii_path=scan_path, clinical=clinical, backbone="resnet34")
    timeout = settings.MRI_FUSION_TIMEOUT_SECONDS if input_mode == "fusion_model" else (
        ASYNC_TIMEOUT_SECONDS if should_run_async() else SYNC_TIMEOUT_SECONDS
    )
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
        input_mode = clinical.get("input_mode", "")
        # Case provenance carries UI/fixture metadata; the trained adapter
        # accepts only its documented clinical feature columns.
        if input_mode == "fusion_model":
            model_clinical = clinical
        elif input_mode == "research_preprocessed_128":
            model_clinical = {}
        else:
            from ml.mri.preprocessing.clinical_features import CLINICAL_FIELDS
            model_clinical = {key: value for key, value in clinical.items() if key in CLINICAL_FIELDS}
        result = _predict_with_timeout(
            scan_path,
            model_clinical,
            input_mode=input_mode,
        )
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
