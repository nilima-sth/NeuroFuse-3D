"""Match a scan's exact session filename to editable research clinical inputs."""

import csv
import math
from pathlib import Path

from django.conf import settings

from ml.mri.preprocessing.clinical_features import CLINICAL_FIELDS


RESEARCH_COLUMN_MAP = {
    "apoe": "apoe",
    "age_at_visit": "age_at_visit",
    "sex": "sex",
    "education_years": "education_years",
    "daddem": "father_dementia_history",
    "momdem": "mother_dementia_history",
    "MMSE": "mmse",
    "ANIMALS": "animal_fluency",
    "tma": "trail_making_a",
    "tmb": "trail_making_b",
    "srtfree": "srt_free",
    "srttotal": "srt_total",
    "VEG": "vegetable_fluency",
    "digsym": "digit_symbol",
    "asscmem": "associative_memory",
    "mentcont": "mental_control",
    "DEP": "depression",
}


def scan_key(filename):
    if not filename or len(filename) > 255 or "/" in filename or "\\" in filename:
        raise ValueError("Supply a NIfTI filename, not a path.")
    for suffix in (".nii.gz", ".nii"):
        if filename.lower().endswith(suffix):
            return filename[:-len(suffix)]
    raise ValueError("Choose a .nii or .nii.gz scan.")


def lookup_scan_clinical(filename):
    key = scan_key(filename)
    with Path(settings.MRI_CLINICAL_CSV_PATH).open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = set(reader.fieldnames or [])
        if {"filename", *CLINICAL_FIELDS}.issubset(columns):
            filename_column = "filename"
            field_columns = {name: name for name in CLINICAL_FIELDS}
        elif {"relative_path", *RESEARCH_COLUMN_MAP.values()}.issubset(columns):
            filename_column = "relative_path"
            field_columns = RESEARCH_COLUMN_MAP
        else:
            raise ValueError("The clinical CSV is missing required columns.")
        matches = []
        for row in reader:
            try:
                row_key = scan_key(Path(row.get(filename_column, "")).name)
            except ValueError:
                continue
            if row_key == key:
                matches.append(row)
    if len(matches) != 1:
        return {"matched": False, "fields": {}, "message": (
            "Multiple CSV rows match this scan; enter values manually." if matches else
            "No matching CSV session filename. Enter values manually or use the patient record."
        )}
    row = matches[0]
    fields = {}
    for name in CLINICAL_FIELDS:
        try:
            value = float(row.get(field_columns[name], ""))
        except (TypeError, ValueError):
            value = None
        if value is not None and not math.isfinite(value):
            value = None
        if name == "sex":
            value = {1: "male", 2: "female"}.get(value, "unknown")
        elif name == "apoe" and value not in (
            {0, 22, 23, 24, 33, 34, 44} if getattr(settings, "MRI_FUSION_ENABLED", False)
            else {22, 23, 24, 33, 34, 44}
        ):
            value = None
        elif name in {"daddem", "momdem"}:
            value = str(int(value)) if value in {0, 1, 5, 9} else None
        fields[name] = value
    return {"matched": True, "filename": Path(row[filename_column]).name, "fields": fields,
            "total_fields": len(CLINICAL_FIELDS), "message":
            "Loaded matching CSV values. Confirm this scan belongs to the selected patient; edit or clear any value before submitting."}
