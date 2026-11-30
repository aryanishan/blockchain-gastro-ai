"""Single-image inference helper for Blockchain Gastro AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
import torch.nn.functional as F

from .model import get_checkpoint_preprocessing_params, load_checkpoint
from .preprocessing import get_eval_transforms, validate_and_convert_rgb

CLINICAL_DISCLAIMER: str = (
    "Research prototype output only. Model confidence reflects softmax probability "
    "over the four trained classes and MUST NOT be interpreted as clinical "
    "diagnostic certainty or used as a substitute for qualified medical judgment."
)


def predict_image(
    image_path: Union[str, Path],
    model_checkpoint: Union[str, Path, Dict[str, Any]],
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Run inference on a single endoscopic image using a saved model checkpoint.

    Steps:
        1. Load the saved model and metadata from `model_checkpoint`.
        2. Load and validate the image at `image_path`.
        3. Convert the image to RGB.
        4. Apply the exact deterministic preprocessing used during training eval.
        5. Perform inference with `torch.no_grad()`.
        6. Return predicted class, per-class probabilities, and confidence score.

    Args:
        image_path: Path to the input endoscopic image file.
        model_checkpoint: Path to the `.pt` checkpoint or an already-loaded dict.
        device: Optional torch device override.

    Returns:
        Dictionary containing `predicted_class`, `predicted_index`, `confidence`,
        `probabilities`, `image_metadata`, `architecture`, and `clinical_disclaimer`.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load saved model & checkpoint metadata
    model, checkpoint = load_checkpoint(model_checkpoint, device=device)
    class_names = list(checkpoint["class_names"])
    image_size, mean, std = get_checkpoint_preprocessing_params(checkpoint)

    # 2 & 3. Load, validate, and convert image to RGB
    rgb_img, report = validate_and_convert_rgb(image_path)
    if not report.is_valid or rgb_img is None:
        raise ValueError(
            f"Image validation failed for '{image_path}': {report.error}"
        )

    # 4. Apply deterministic preprocessing matching training validation/test pipeline
    eval_transform = get_eval_transforms(image_size=image_size, mean=mean, std=std)
    input_tensor = eval_transform(rgb_img).unsqueeze(0).to(device)

    # 5. Perform inference
    model.eval()
    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    # 6-8. Format prediction results
    probabilities = {
        cls_name: float(prob) for cls_name, prob in zip(class_names, probs)
    }
    predicted_index = int(max(range(len(probs)), key=lambda i: probs[i]))
    predicted_class = class_names[predicted_index]
    confidence = float(probs[predicted_index])

    return {
        "predicted_class": predicted_class,
        "predicted_index": predicted_index,
        "confidence": confidence,
        "probabilities": probabilities,
        "image_metadata": {
            "path": str(image_path),
            "original_width": report.width,
            "original_height": report.height,
            "original_mode": report.mode,
            "original_format": report.image_format,
            "preprocessed_size": [image_size, image_size],
        },
        "architecture": checkpoint.get("architecture"),
        "clinical_disclaimer": CLINICAL_DISCLAIMER,
    }
