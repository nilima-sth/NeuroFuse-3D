"""Small helpers and constants shared by MRI preprocessing and inference.

They were moved here from the older three-class modules so that the binary Fusion
Model does not depend on that legacy code. Behaviour is unchanged.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

# Fingerprint of the preprocessing settings that produced the model's 128³ scans.
PREPROCESSING_FINGERPRINT = "ff1dda7e0e2ff8152f1f0dd1f863688b663116b32b687a8308819f4d164d6a12"

# Web-form clinical field name -> training column name.
CLINICAL_COLUMN_MAP = {
    "apoe": "apoe", "age_at_visit": "age_at_visit", "sex": "sex",
    "education_years": "education_years", "daddem": "father_dementia_history",
    "momdem": "mother_dementia_history", "MMSE": "mmse", "ANIMALS": "animal_fluency",
    "tma": "trail_making_a", "tmb": "trail_making_b", "srtfree": "srt_free",
    "srttotal": "srt_total", "VEG": "vegetable_fluency", "digsym": "digit_symbol",
    "asscmem": "associative_memory", "mentcont": "mental_control", "DEP": "depression",
}

# The web-form clinical field names, in training order.
CLINICAL_FIELDS = list(CLINICAL_COLUMN_MAP)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clinical_frame(clinical):
    """Map editable web fields to the exact training columns; preserve real zeroes."""
    unknown = set(clinical) - set(CLINICAL_COLUMN_MAP)
    if unknown:
        raise ValueError(f"Unrecognized Fusion Model clinical fields: {sorted(unknown)}")
    values = {}
    for web_name, training_name in CLINICAL_COLUMN_MAP.items():
        value = clinical.get(web_name)
        number = np.nan if value in (None, "") else float(value)
        if np.isinf(number):
            raise ValueError(f"Clinical input {web_name} must be finite.")
        values[training_name] = number
    if not np.isnan(values["mmse"]) and not 0 <= values["mmse"] <= 30:
        raise ValueError("MMSE must be between 0 and 30.")
    return pd.DataFrame([values])


def load_research_volume(nii_path: str | Path):
    """Load one final research-pipeline NIfTI as ``[1, 1, 128, 128, 128]``."""
    import nibabel as nib
    import torch

    path = Path(nii_path)
    try:
        image = nib.load(str(path))
        volume = np.asarray(image.dataobj, dtype=np.float32)
    except Exception as error:
        raise ValueError("The research input is not a readable NIfTI volume.") from error

    if image.ndim != 3 or volume.shape != (128, 128, 128):
        raise ValueError(
            f"Research inference requires an already-preprocessed 3D 128³ volume; got {volume.shape}."
        )
    if not np.isfinite(volume).all():
        raise ValueError("Research inference input contains NaN or infinite values.")
    if not np.any(volume != 0):
        raise ValueError("Research inference input has an empty brain region.")
    return torch.from_numpy(np.ascontiguousarray(volume)).unsqueeze(0).unsqueeze(0)
