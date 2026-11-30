"""EfficientNet-B0 architecture definition and checkpoint serialization."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights

from .config import (
    CLASS_TO_IDX,
    DROPOUT_RATE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGE_SIZE,
    MODEL_ARCHITECTURE,
    TARGET_CLASSES,
)


def build_efficientnet_b0(
    num_classes: int = len(TARGET_CLASSES),
    pretrained: bool = True,
    dropout_rate: float = DROPOUT_RATE,
) -> nn.Module:
    """Create an EfficientNet-B0 model adapted for multi-class GI disease classification."""
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_rate, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze EfficientNet feature extractor parameters while keeping head trainable."""
    if hasattr(model, "features"):
        for param in model.features.parameters():
            param.requires_grad = trainable
    if hasattr(model, "classifier"):
        for param in model.classifier.parameters():
            param.requires_grad = True


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts for a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_parameters": total, "trainable_parameters": trainable}


def save_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    class_names: List[str],
    class_to_idx: Dict[str, int],
    image_size: int,
    normalization_mean: Tuple[float, float, float],
    normalization_std: Tuple[float, float, float],
    architecture: str,
    training_config: Dict[str, Any],
    best_val_metrics: Dict[str, Any],
    history: Optional[Dict[str, List[float]]] = None,
) -> Path:
    """Save model weights and complete inference/training metadata outside GitHub."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "class_names": list(class_names),
        "class_to_idx": dict(class_to_idx),
        "idx_to_class": {idx: name for name, idx in class_to_idx.items()},
        "image_size": int(image_size),
        "normalization": {
            "mean": list(normalization_mean),
            "std": list(normalization_std),
        },
        "architecture": architecture,
        "training_config": training_config,
        "best_val_metrics": best_val_metrics,
        "history": history or {},
    }
    torch.save(payload, path)
    return path


def load_checkpoint(
    model_checkpoint: Union[str, Path, Dict[str, Any]],
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load a saved EfficientNet-B0 checkpoint and reconstruct the model for eval/inference.

    Args:
        model_checkpoint: Path to `.pt` checkpoint file or an already-loaded checkpoint dict.
        device: Target PyTorch device (defaults to CUDA if available else CPU).

    Returns:
        Tuple of (model_in_eval_mode, checkpoint_metadata_dict).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if isinstance(model_checkpoint, (str, Path)):
        ckpt_path = Path(model_checkpoint)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    elif isinstance(model_checkpoint, dict):
        checkpoint = model_checkpoint
    else:
        raise TypeError(
            "model_checkpoint must be a file path or a checkpoint dictionary."
        )

    required_keys = {
        "model_state_dict",
        "class_names",
        "class_to_idx",
        "image_size",
        "normalization",
        "architecture",
    }
    missing = required_keys - set(checkpoint.keys())
    if missing:
        raise ValueError(f"Checkpoint is missing required keys: {sorted(missing)}")

    architecture = str(checkpoint["architecture"])
    if architecture != MODEL_ARCHITECTURE:
        raise ValueError(
            f"Unsupported checkpoint architecture '{architecture}'. "
            f"Expected '{MODEL_ARCHITECTURE}'."
        )

    class_names: List[str] = list(checkpoint["class_names"])
    training_cfg = checkpoint.get("training_config", {})
    dropout_rate = float(training_cfg.get("dropout_rate", DROPOUT_RATE))

    model = build_efficientnet_b0(
        num_classes=len(class_names),
        pretrained=False,
        dropout_rate=dropout_rate,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def get_checkpoint_preprocessing_params(
    checkpoint: Dict[str, Any],
) -> Tuple[int, Tuple[float, float, float], Tuple[float, float, float]]:
    """Extract image_size, mean, and std from a loaded checkpoint dictionary."""
    image_size = int(checkpoint.get("image_size", IMAGE_SIZE))
    norm = checkpoint.get("normalization", {})
    mean = tuple(float(x) for x in norm.get("mean", IMAGENET_MEAN))
    std = tuple(float(x) for x in norm.get("std", IMAGENET_STD))
    return image_size, mean, std  # type: ignore[return-value]
