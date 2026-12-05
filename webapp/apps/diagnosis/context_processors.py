from __future__ import annotations

from src.config import TARGET_CLASSES
from src.predict import CLINICAL_DISCLAIMER

from .services import find_active_checkpoint_path


def clinical_context(request):
    """Global template context for clinical disclaimer and lightweight model status."""
    return {
        "CLINICAL_DISCLAIMER": CLINICAL_DISCLAIMER,
        "TARGET_CLASSES": list(TARGET_CLASSES),
        "MODEL_CHECKPOINT_READY": find_active_checkpoint_path() is not None,
    }
