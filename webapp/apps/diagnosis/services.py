"""ML model loading, caching, checkpoint management, and inference service."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from django.conf import settings

from src.config import (
    CLASS_TO_IDX,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODEL_ARCHITECTURE,
    TARGET_CLASSES,
)
from src.predict import CLINICAL_DISCLAIMER

from .gradcam import generate_gradcam_overlay

_MODEL_LOCK = threading.Lock()
_CACHED_STATE: Dict[str, Any] = {
    "path": None,
    "mtime": None,
    "sha256": None,
    "model": None,
    "checkpoint": None,
    "device": None,
}


class ModelNotReadyError(RuntimeError):
    """Raised when PyTorch or a trained checkpoint is not available for inference."""


def compute_sha256_bytes(data: bytes) -> str:
    """Compute hex SHA-256 digest for raw bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(path: Path) -> str:
    """Stream-compute hex SHA-256 digest for a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_active_checkpoint_path() -> Optional[Path]:
    """Locate the first existing trained checkpoint file from configured search paths."""
    for candidate in settings.CHECKPOINT_SEARCH_PATHS:
        if candidate and candidate.is_file():
            return candidate
    return None


def _is_torch_available() -> Tuple[bool, Optional[str]]:
    try:
        import torch

        return True, str(torch.__version__)
    except ImportError:
        return False, None


def clear_model_cache() -> None:
    """Invalidate the cached in-memory model so next inference reloads from disk."""
    with _MODEL_LOCK:
        _CACHED_STATE.update(
            {
                "path": None,
                "mtime": None,
                "sha256": None,
                "model": None,
                "checkpoint": None,
                "device": None,
            }
        )


def _get_loaded_model() -> Tuple[Any, Dict[str, Any], Any, Path, str]:
    """Load and cache the EfficientNet-B0 checkpoint in memory."""
    torch_ok, _ = _is_torch_available()
    if not torch_ok:
        raise ModelNotReadyError(
            "PyTorch and torchvision are not installed in this Python environment. "
            "Install webapp/requirements.txt to enable live model inference."
        )

    ckpt_path = find_active_checkpoint_path()
    if ckpt_path is None:
        search_str = ", ".join(str(p) for p in settings.CHECKPOINT_SEARCH_PATHS)
        raise ModelNotReadyError(
            f"No trained checkpoint found. Place 'best_efficientnet_b0.pt' from Google Colab "
            f"into '{settings.CHECKPOINT_DIR}' (or upload it on the Model Status page). "
            f"Searched: {search_str}"
        )

    import torch
    from src.model import load_checkpoint

    mtime = ckpt_path.stat().st_mtime
    with _MODEL_LOCK:
        if (
            _CACHED_STATE["model"] is not None
            and _CACHED_STATE["path"] == str(ckpt_path)
            and _CACHED_STATE["mtime"] == mtime
        ):
            return (
                _CACHED_STATE["model"],
                _CACHED_STATE["checkpoint"],
                _CACHED_STATE["device"],
                ckpt_path,
                _CACHED_STATE["sha256"],
            )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, checkpoint = load_checkpoint(ckpt_path, device=device)
        ckpt_sha256 = compute_sha256_file(ckpt_path)

        _CACHED_STATE.update(
            {
                "path": str(ckpt_path),
                "mtime": mtime,
                "sha256": ckpt_sha256,
                "model": model,
                "checkpoint": checkpoint,
                "device": device,
            }
        )
        return model, checkpoint, device, ckpt_path, ckpt_sha256


def get_model_status() -> Dict[str, Any]:
    """Return full runtime, device, checkpoint, and Colab training history metadata."""
    torch_ok, torch_ver = _is_torch_available()
    ckpt_path = find_active_checkpoint_path()

    device_info = {"device": "unavailable", "gpu_name": None, "cuda_available": False}
    if torch_ok:
        import torch

        cuda_ok = torch.cuda.is_available()
        device_info = {
            "device": "cuda" if cuda_ok else "cpu",
            "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else None,
            "cuda_available": cuda_ok,
        }

    status: Dict[str, Any] = {
        "torch_available": torch_ok,
        "torch_version": torch_ver,
        "device_info": device_info,
        "checkpoint_found": ckpt_path is not None,
        "checkpoint_loaded": False,
        "checkpoint_path": str(ckpt_path) if ckpt_path else None,
        "expected_checkpoint_dir": str(settings.CHECKPOINT_DIR),
        "expected_filename": settings.DEFAULT_CHECKPOINT_FILENAME,
        "search_paths": [str(p) for p in settings.CHECKPOINT_SEARCH_PATHS],
        "architecture": MODEL_ARCHITECTURE,
        "target_classes": list(TARGET_CLASSES),
        "class_to_idx": dict(CLASS_TO_IDX),
        "image_size": IMAGE_SIZE,
        "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "clinical_disclaimer": CLINICAL_DISCLAIMER,
        "checkpoint_sha256": None,
        "best_val_metrics": {},
        "training_config": {},
        "history": {},
        "error": None,
    }

    if torch_ok and ckpt_path is not None:
        try:
            _, checkpoint, _, resolved_path, ckpt_sha256 = _get_loaded_model()
            status.update(
                {
                    "checkpoint_loaded": True,
                    "checkpoint_path": str(resolved_path),
                    "checkpoint_sha256": ckpt_sha256,
                    "architecture": checkpoint.get("architecture", MODEL_ARCHITECTURE),
                    "target_classes": list(checkpoint.get("class_names", TARGET_CLASSES)),
                    "class_to_idx": dict(checkpoint.get("class_to_idx", CLASS_TO_IDX)),
                    "image_size": int(checkpoint.get("image_size", IMAGE_SIZE)),
                    "normalization": checkpoint.get(
                        "normalization",
                        {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
                    ),
                    "best_val_metrics": checkpoint.get("best_val_metrics", {}),
                    "training_config": checkpoint.get("training_config", {}),
                    "history": checkpoint.get("history", {}),
                }
            )
        except Exception as exc:
            status["error"] = str(exc)
    elif not torch_ok:
        status["error"] = (
            "PyTorch is not installed in the current Python environment. "
            "Install dependencies from webapp/requirements.txt."
        )
    else:
        status["error"] = (
            f"Checkpoint '{settings.DEFAULT_CHECKPOINT_FILENAME}' not found yet. "
            "Upload your Colab-trained .pt checkpoint below or copy it into checkpoints/."
        )

    return status


def save_uploaded_checkpoint(uploaded_file) -> Dict[str, Any]:
    """Validate an uploaded .pt checkpoint with src.model.load_checkpoint and activate it."""
    torch_ok, _ = _is_torch_available()
    if not torch_ok:
        raise ModelNotReadyError(
            "PyTorch is required to validate and load the uploaded checkpoint."
        )

    from src.model import load_checkpoint

    filename = Path(uploaded_file.name).name
    if not filename.endswith((".pt", ".pth", ".ckpt")):
        raise ValueError("Checkpoint file must have a .pt, .pth, or .ckpt extension.")

    settings.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    target_path = settings.CHECKPOINT_DIR / settings.DEFAULT_CHECKPOINT_FILENAME

    with tempfile.NamedTemporaryFile(
        dir=str(settings.CHECKPOINT_DIR),
        suffix=".pt.tmp",
        delete=False,
    ) as tmp_file:
        for chunk in uploaded_file.chunks():
            tmp_file.write(chunk)
        tmp_path = Path(tmp_file.name)

    try:
        # Validate checkpoint structure and state_dict before replacing active weights
        load_checkpoint(tmp_path)
        shutil.move(str(tmp_path), str(target_path))
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    clear_model_cache()
    return get_model_status()


def run_endoscopy_inference(
    image_path: Path,
    generate_gradcam: bool = True,
) -> Dict[str, Any]:
    """Validate an image and run EfficientNet-B0 inference using the cached checkpoint."""
    from src.preprocessing import validate_and_convert_rgb

    rgb_img, report = validate_and_convert_rgb(image_path)
    if not report.is_valid or rgb_img is None:
        raise ValueError(f"Image validation failed: {report.error}")

    model, checkpoint, device, ckpt_path, ckpt_sha256 = _get_loaded_model()

    import torch
    import torch.nn.functional as F
    from src.model import get_checkpoint_preprocessing_params
    from src.preprocessing import get_eval_transforms

    class_names = list(checkpoint["class_names"])
    image_size, mean, std = get_checkpoint_preprocessing_params(checkpoint)
    eval_transform = get_eval_transforms(image_size=image_size, mean=mean, std=std)
    input_tensor = eval_transform(rgb_img).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    probabilities = {cls_name: float(prob) for cls_name, prob in zip(class_names, probs)}
    predicted_index = int(max(range(len(probs)), key=lambda i: probs[i]))
    predicted_class = class_names[predicted_index]
    confidence = float(probs[predicted_index])

    gradcam_png: Optional[bytes] = None
    if generate_gradcam:
        gradcam_png = generate_gradcam_overlay(
            model=model,
            input_tensor=input_tensor,
            original_rgb=rgb_img,
            target_class_idx=predicted_index,
            image_size=image_size,
        )

    return {
        "predicted_class": predicted_class,
        "predicted_index": predicted_index,
        "confidence": confidence,
        "probabilities": probabilities,
        "image_metadata": {
            "original_width": report.width,
            "original_height": report.height,
            "original_mode": report.mode,
            "original_format": report.image_format,
            "min_pixel_std": round(float(report.min_pixel_std), 3),
            "preprocessed_size": [image_size, image_size],
        },
        "architecture": str(checkpoint.get("architecture", MODEL_ARCHITECTURE)),
        "checkpoint_name": ckpt_path.name,
        "checkpoint_sha256": ckpt_sha256,
        "gradcam_png": gradcam_png,
        "clinical_disclaimer": CLINICAL_DISCLAIMER,
    }
