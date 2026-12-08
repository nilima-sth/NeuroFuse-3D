"""Pinned identity of the selected MRI + clinical + MMSE late-fusion model."""

MODEL_NAME = "Fusion Model"
MODEL_VERSION = "fusion-v1-r4-xgb-mmse"
PIPELINE_VERSION = "resnet34-128-xgboost-mmse-v1"
INPUT_MODE = "fusion_model"
CLASS_NAMES = ("Non_Demented", "Early_Impairment", "Dementia")
PREPROCESSING_FINGERPRINT = "ff1dda7e0e2ff8152f1f0dd1f863688b663116b32b687a8308819f4d164d6a12"
ARTIFACTS = {
    "mri_clinical_mmse_model.ubj": "f9e43a1d5d29c6483d57018599cd2dd20ede5b0c1aaae46eb0856ebdd729e9b6",
    "mri_clinical_mmse_transform.json": "f2e8983ba9dfecae6119dd22fb2fe3eab762e5980f7dae038ce24dc1ca87f31a",
    "mri_clinical_mmse_feature_names.json": "93bb675cf019ef36a214fbd0c4f6b187736d39ae4d207d337208684ad853eb6f",
}
CLINICAL_COLUMN_MAP = {
    "apoe": "apoe", "age_at_visit": "age_at_visit", "sex": "sex",
    "education_years": "education_years", "daddem": "father_dementia_history",
    "momdem": "mother_dementia_history", "MMSE": "mmse", "ANIMALS": "animal_fluency",
    "tma": "trail_making_a", "tmb": "trail_making_b", "srtfree": "srt_free",
    "srttotal": "srt_total", "VEG": "vegetable_fluency", "digsym": "digit_symbol",
    "asscmem": "associative_memory", "mentcont": "mental_control", "DEP": "depression",
}
