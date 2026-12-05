"""Django settings for Blockchain Gastro AI."""

from __future__ import annotations

import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BASE_DIR.parent
ML_MODEL_DIR = REPO_ROOT / "ml-model"

# Ensure both webapp/ and ml-model/ are importable
for _path in (str(BASE_DIR), str(ML_MODEL_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

try:
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
except ImportError:
    pass

SECRET_KEY = os.environ.get(
    "DJANGO_SECRET_KEY",
    "django-insecure-blockchain-gastro-ai-dev-key-change-in-production",
)

DEBUG = os.environ.get("DJANGO_DEBUG", "True").lower() in {"1", "true", "yes"}

ALLOWED_HOSTS = [
    h.strip()
    for h in os.environ.get("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1,[::1]").split(",")
    if h.strip()
]

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "apps.accounts.apps.AccountsConfig",
    "apps.diagnosis.apps.DiagnosisConfig",
    "apps.blockchain.apps.BlockchainConfig",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "gastro_ai.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
                "apps.diagnosis.context_processors.clinical_context",
            ],
        },
    },
]

WSGI_APPLICATION = "gastro_ai.wsgi.application"
ASGI_APPLICATION = "gastro_ai.asgi.application"

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": Path(os.environ.get("DJANGO_DB_PATH", str(BASE_DIR / "db.sqlite3"))),
    }
}

AUTH_USER_MODEL = "accounts.ClinicianUser"

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

STATIC_URL = "/static/"
STATICFILES_DIRS = [BASE_DIR / "static"]
STATIC_ROOT = BASE_DIR / "staticfiles"

MEDIA_URL = "/media/"
MEDIA_ROOT = BASE_DIR / "media"

LOGIN_URL = "accounts:login"
LOGIN_REDIRECT_URL = "diagnosis:dashboard"
LOGOUT_REDIRECT_URL = "accounts:login"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# File upload limits (allow up to 150 MB so Colab .pt checkpoints can be uploaded via UI)
DATA_UPLOAD_MAX_MEMORY_SIZE = 157286400  # 150 MB
FILE_UPLOAD_MAX_MEMORY_SIZE = 157286400  # 150 MB

# ---------------------------------------------------------------------------
# ML Model & Checkpoint Configuration
# ---------------------------------------------------------------------------
CHECKPOINT_DIR = Path(
    os.environ.get("GASTRO_CHECKPOINT_DIR", str(REPO_ROOT / "checkpoints"))
)
DEFAULT_CHECKPOINT_FILENAME = os.environ.get(
    "GASTRO_CHECKPOINT_FILENAME", "best_efficientnet_b0.pt"
)
CHECKPOINT_SEARCH_PATHS = [
    Path(os.environ["GASTRO_CHECKPOINT_PATH"])
    if os.environ.get("GASTRO_CHECKPOINT_PATH")
    else None,
    CHECKPOINT_DIR / DEFAULT_CHECKPOINT_FILENAME,
    REPO_ROOT / "tmp_checkpoints" / DEFAULT_CHECKPOINT_FILENAME,
    Path("/content/checkpoints") / DEFAULT_CHECKPOINT_FILENAME,
]
CHECKPOINT_SEARCH_PATHS = [p for p in CHECKPOINT_SEARCH_PATHS if p is not None]

BLOCKCHAIN_SIGNING_SECRET = os.environ.get(
    "GASTRO_BLOCKCHAIN_SECRET",
    SECRET_KEY,
)
