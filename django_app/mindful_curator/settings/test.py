"""Fast, deterministic settings for automated tests."""

from .base import *  # noqa: F403

SECRET_KEY = "test-only-neurofuse-secret-key-not-for-any-deployment"
DEBUG = False
ALLOWED_HOSTS = ["testserver", "localhost", "127.0.0.1"]
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": ":memory:",
    }
}
PASSWORD_HASHERS = ["django.contrib.auth.hashers.MD5PasswordHasher"]
EMAIL_BACKEND = "django.core.mail.backends.locmem.EmailBackend"
INFERENCE_JOBS_EAGER = False
MRI_FUSION_ENABLED = False  # Individual integration tests enable the new route explicitly.

# The voice classifier has been removed. This flag only shows saved legacy
# results (read-only history), so keep it on here to cover that display. Tests
# that check the hidden behaviour override it to False.
VOICE_SCREENING_ENABLED = True

LOGGING["root"]["level"] = "WARNING"  # noqa: F405
LOGGING["loggers"]["core"]["level"] = "WARNING"  # noqa: F405
LOGGING["loggers"]["django.server"]["level"] = "WARNING"  # noqa: F405
