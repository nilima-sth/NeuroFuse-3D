"""
Single-record clinical feature vector -- the live-request counterpart
to build_clinical_features.py's batch pipeline.

build_clinical_features.py joins hundreds of OASIS-3 UDS export rows
against MRI session filenames via a ±180-day nearest-visit match
(nearest_match() / merge_asof) to build aligned_clinical_features.csv
for training. That matching step doesn't apply here: at inference time
the caller (a Django view) already has one patient's current clinical
values in hand and supplies them directly -- there's no second visit
to search for and no scan-to-visit day-delta to compute.

What DOES have to match exactly is which 17 columns final_models/*/
fusion_report.json's `feature_columns` expects and their encoding.
Per build_clinical_features.py's load_demographics()/load_cdr()/
load_cognitive()/load_diagnoses(), none of the OASIS-3 UDS export
columns used here are re-encoded -- they're already numeric in the
source CSVs (verified against data/clinical_raw/*.csv):

    sex          1 or 2                          (OASIS3 GENDER coding)
    apoe         one of 22/23/24/33/34/44, or     (2-digit allele-pair
                 missing/NaN for "not tested"      genotype code; 0 is
                                                    a "not tested"
                                                    sentinel -- pass NaN
                                                    instead of 0)
    daddem       0, 1, 5, or 9                    (UDS family-history
    momdem       0, 1, 5, or 9                     code; 5/9 are the
                                                    source's own
                                                    unknown/n-a codes,
                                                    passed through
                                                    as-is -- NOT
                                                    remapped, matching
                                                    training exactly)
    age_at_visit, education_years, MMSE, ANIMALS, tma, tmb, srtfree,
    srttotal, VEG, digsym, asscmem, mentcont, DEP
                 plain numeric values, same units/scale as the source
                 UDS instrument (e.g. MMSE 0-30).

Any field the caller doesn't have should be omitted (or set to None) --
XGBoost's native missing-value handling covers it, same as the ~1300
NaN cells already present in training (no imputation anywhere in this
pipeline, by design; see train_xgboost_fusion.py's module docstring).
"""

from typing import Optional

import numpy as np
import pandas as pd

# Must match training/train_xgboost_fusion.py's DEMOGRAPHIC_FEATURES +
# COGNITIVE_FEATURES exactly (order doesn't matter here -- inference.py
# reindexes to the fusion report's authoritative feature_columns order
# before calling predict_proba). CDR_FEATURES are deliberately absent:
# the shipped fusion models were trained with --exclude_cdr_features
# (the default), so CDRSUM/memory/orient/judgment/commun/homehobb/
# perscare are never part of X and must not be accepted here either.
CLINICAL_FIELDS = [
    "apoe", "age_at_visit", "sex", "education_years", "daddem", "momdem",
    "MMSE", "ANIMALS", "tma", "tmb", "srtfree", "srttotal", "VEG",
    "digsym", "asscmem", "mentcont", "DEP",
]


def build_clinical_row(clinical: dict) -> pd.Series:
    """Raw per-patient clinical dict -> a pandas Series of exactly
    CLINICAL_FIELDS, missing/unrecognized-as-empty fields as NaN,
    ready to be concatenated with CNN probabilities and reindexed to
    a fusion model's feature_columns order.

    Raises on any key in `clinical` that isn't a recognized field, so
    a typo'd field name (or a CDR field the fusion model was
    deliberately trained without) fails loudly instead of silently
    being dropped.
    """
    unknown = set(clinical.keys()) - set(CLINICAL_FIELDS)
    if unknown:
        raise KeyError(
            f"Unrecognized clinical field(s): {sorted(unknown)}. "
            f"Expected a subset of: {CLINICAL_FIELDS}"
        )

    values: dict[str, Optional[float]] = {}
    for field in CLINICAL_FIELDS:
        v = clinical.get(field, None)
        values[field] = np.nan if v is None else float(v)

    return pd.Series(values, index=CLINICAL_FIELDS, dtype="float64")
