"""Local developer settings. Never use this profile for a deployment."""

import os

from .base import *  # noqa: F403

SECRET_KEY = os.environ.get(
    "DJANGO_SECRET_KEY",
    "local-only-neurofuse-development-key-change-before-deploying",
)
DEBUG = os.environ.get("DJANGO_DEBUG", "1").strip().lower() in {"1", "true", "yes", "on"}
ALLOWED_HOSTS = [
    host.strip()
    for host in os.environ.get(
        "DJANGO_ALLOWED_HOSTS", "127.0.0.1,localhost,testserver"
    ).split(",")
    if host.strip()
]

if os.environ.get("DJANGO_USE_SQLITE", "1").strip().lower() in {"1", "true", "yes", "on"}:
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": BASE_DIR / "db.sqlite3",  # noqa: F405
        }
    }
else:
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.postgresql",
            "NAME": os.environ.get("DB_NAME", "neurofuse"),
            "USER": os.environ.get("DB_USER", "neurofuse_user"),
            "PASSWORD": os.environ.get("DB_PASSWORD", ""),
            "HOST": os.environ.get("DB_HOST", "localhost"),
            "PORT": os.environ.get("DB_PORT", "5432"),
            "CONN_MAX_AGE": 60,
        }
    }

EMAIL_BACKEND = "django.core.mail.backends.console.EmailBackend"
INFERENCE_JOBS_EAGER = os.environ.get("INFERENCE_JOBS_EAGER", "0") == "1"
MRI_DEMO_ENABLED = os.environ.get("MRI_DEMO_ENABLED", "1").strip().lower() in {"1", "true", "yes", "on"}
MRI_RESEARCH_128_ENABLED = (
    os.environ.get("MRI_RESEARCH_128_ENABLED", "1").strip().lower() in {"1", "true", "yes", "on"}
    and MRI_RESEARCH_128_CHECKPOINT.is_file()  # noqa: F405
)
MRI_FUSION_ENABLED = os.environ.get("MRI_FUSION_ENABLED", "1").strip().lower() in {"1", "true", "yes", "on"}
if MRI_FUSION_ENABLED:
    MRI_DEMO_FIXTURE_DIR = MRI_FUSION_PROCESSED_DIR / "Non_Demented"  # noqa: F405
    if not os.environ.get("MRI_CLINICAL_CSV_PATH", "").strip():
        binary_cohort = MRI_BINARY_ARTIFACT_DIR.resolve().parent / "cohort.csv"  # noqa: F405
        MRI_CLINICAL_CSV_PATH = (binary_cohort if binary_cohort.is_file() else
                                 REPO_ROOT / "data/processed/fusion/mri_clinical_fusion_manifest.csv")  # noqa: F405
