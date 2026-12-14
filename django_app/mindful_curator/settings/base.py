"""Settings shared by every NeuroFuse environment."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BASE_DIR.parent
load_dotenv(BASE_DIR / ".env")

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "core",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "core.middleware.RequestContextMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
    "core.middleware.ClinicalSecurityHeadersMiddleware",
]

ROOT_URLCONF = "mindful_curator.urls"
TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "mindful_curator.wsgi.application"
ASGI_APPLICATION = "mindful_curator.asgi.application"

AUTHENTICATION_BACKENDS = [
    "core.auth_backends.EmailBackend",
    "django.contrib.auth.backends.ModelBackend",
]
AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

LANGUAGE_CODE = "en-us"
TIME_ZONE = "Asia/Kathmandu"
USE_I18N = True
USE_TZ = True

STATIC_URL = "/static/"
STATICFILES_DIRS = [BASE_DIR / "static"]
STATIC_ROOT = BASE_DIR / "staticfiles"
MEDIA_URL = "/protected-media/"
MEDIA_ROOT = BASE_DIR / "media"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
LOGIN_URL = "login"
LOGIN_REDIRECT_URL = "dashboard"
LOGOUT_REDIRECT_URL = "home"

SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_SAMESITE = "Lax"
CSRF_COOKIE_SAMESITE = "Lax"
X_FRAME_OPTIONS = "DENY"
SECURE_CONTENT_TYPE_NOSNIFF = True
SECURE_REFERRER_POLICY = "same-origin"

# Django rejects the request body before a view can read an unbounded upload.
DATA_UPLOAD_MAX_MEMORY_SIZE = 35 * 1024 * 1024
FILE_UPLOAD_MAX_MEMORY_SIZE = 2 * 1024 * 1024
VOICE_MAX_UPLOAD_BYTES = 30 * 1024 * 1024
MRI_MAX_UPLOAD_BYTES = 512 * 1024 * 1024

INFERENCE_JOBS_EAGER = False
INFERENCE_JOB_MAX_ATTEMPTS = 3
INFERENCE_JOB_POLL_SECONDS = 2.0
MODEL_MANIFEST_PATH = REPO_ROOT / "configs" / "model_manifest.json"
MRI_DEMO_FIXTURE_DIR = REPO_ROOT / "data" / "data" / "preprocessed" / "0_Non_Demented"
_LEGACY_MRI_CLINICAL_CSV = REPO_ROOT / "aligned_clinical_features.csv"
_RESEARCH_MRI_CLINICAL_CSV = REPO_ROOT / "data/processed/fusion/mri_clinical_fusion_manifest.csv"
MRI_CLINICAL_CSV_PATH = Path(
    os.environ.get("MRI_CLINICAL_CSV_PATH", "").strip()
    or (_LEGACY_MRI_CLINICAL_CSV if _LEGACY_MRI_CLINICAL_CSV.is_file() else _RESEARCH_MRI_CLINICAL_CSV)
)
MRI_RESEARCH_128_CHECKPOINT = Path(
    os.environ.get("MRI_RESEARCH_128_CHECKPOINT", "").strip()
    or REPO_ROOT / "data/processed/.training_runs/resnet34_r4_corrected_weighted_ce/best_checkpoint.pt"
)
MRI_RESEARCH_128_CHECKPOINT_SHA256 = os.environ.get(
    "MRI_RESEARCH_128_CHECKPOINT_SHA256",
    "29530c6497dca25f5c3bee59a198a32daf3de453f948cd62f6ab9a8a25bf49a4",
).strip().lower()
MRI_RESEARCH_128_ENABLED = False

# Selected MRI + clinical + MMSE model. Binary artifacts stay outside source control.
MRI_FUSION_ENABLED = os.environ.get("MRI_FUSION_ENABLED", "0").strip().lower() in {"1", "true", "yes", "on"}
MRI_FUSION_ARTIFACT_DIR = Path(
    os.environ.get("MRI_FUSION_ARTIFACT_DIR", "").strip() or REPO_ROOT / "ml/mri/final_models/fusion_v1"
)
MRI_FUSION_PROCESSED_DIR = REPO_ROOT / "data/processed"
MRI_BINARY_ARTIFACT_DIR = Path(
    os.environ.get("MRI_BINARY_ARTIFACT_DIR", "").strip() or REPO_ROOT / "ml/mri/final_models/binary_v1"
)
MRI_FUSION_SPLIT_MANIFEST = REPO_ROOT / "data/manifests/mri_training_split.csv"
MRI_FUSION_WORK_DIR = Path(os.environ.get("MRI_FUSION_WORK_DIR", "").strip() or MEDIA_ROOT / ".fusion_preprocessing")
MRI_FUSION_PREPROCESS_PYTHON = Path(
    os.environ.get("MRI_FUSION_PREPROCESS_PYTHON", "").strip() or REPO_ROOT / ".venv/bin/python"
)
MRI_FUSION_TIMEOUT_SECONDS = 900

PASSWORD_RESET_TIMEOUT = 60 * 60
DEFAULT_FROM_EMAIL = "NeuroFuse <no-reply@localhost>"

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "json": {"()": "core.logging.JsonFormatter"},
    },
    "handlers": {
        "console": {"class": "logging.StreamHandler", "formatter": "json"},
    },
    "root": {"handlers": ["console"], "level": "INFO"},
    "loggers": {
        "django.server": {"handlers": ["console"], "level": "INFO", "propagate": False},
        "core": {"handlers": ["console"], "level": "INFO", "propagate": False},
    },
}

# Live feature extraction is experimental and disabled by default.
VOICE_LIVE_CAPTURE_ENABLED = os.environ.get(
    "VOICE_LIVE_CAPTURE_ENABLED", "0"
).strip().lower() in {"1", "true", "yes", "on"}

# Enable explicitly for the stored-feature research demonstration.
VOICE_SCREENING_ENABLED = os.environ.get(
    "VOICE_SCREENING_ENABLED", "0"
).strip().lower() in {"1", "true", "yes", "on"}
