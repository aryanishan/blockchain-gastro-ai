"""Grad-CAM visual saliency overlay generator for EfficientNet-B0."""

from __future__ import annotations

import io
from typing import Optional

import numpy as np
from PIL import Image


def generate_gradcam_overlay(
    model,
    input_tensor,
    original_rgb: Image.Image,
    target_class_idx: int,
    image_size: int = 224,
) -> Optional[bytes]:
    """Generate a PNG Grad-CAM heatmap blended onto the resized endoscopic image.

    Returns PNG bytes or None if Grad-CAM cannot be computed cleanly.
    """
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return None

    if not hasattr(model, "features") or len(model.features) == 0:
        return None

    target_layer = model.features[-1]
    activations = []
    gradients = []

    def forward_hook(_module, _inp, output):
        activations.append(output.detach())

    def backward_hook(_module, _grad_in, grad_out):
        if grad_out and grad_out[0] is not None:
            gradients.append(grad_out[0].detach())

    fwd_handle = target_layer.register_forward_hook(forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        inp = input_tensor.clone().detach().requires_grad_(True)
        logits = model(inp)
        score = logits[0, target_class_idx]
        score.backward()

        if not activations or not gradients:
            return None

        act = activations[0][0]  # (C, H, W)
        grad = gradients[0][0]  # (C, H, W)
        weights = grad.mean(dim=(1, 2), keepdim=True)  # (C, 1, 1)
        cam = (weights * act).sum(dim=0)  # (H, W)
        cam = F.relu(cam)

        cam_min = cam.min()
        cam_max = cam.max()
        if (cam_max - cam_min) > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)

        cam_resized = F.interpolate(
            cam.unsqueeze(0).unsqueeze(0),
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze().cpu().numpy()

        # Simple Jet-like thermal colormap using NumPy (no matplotlib dependency required)
        heat = _apply_thermal_colormap(cam_resized)
        base = np.asarray(original_rgb.resize((image_size, image_size)), dtype=np.float32)
        blended = np.clip(0.58 * base + 0.42 * heat, 0, 255).astype(np.uint8)

        buf = io.BytesIO()
        Image.fromarray(blended).save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return None
    finally:
        fwd_handle.remove()
        bwd_handle.remove()
        model.zero_grad(set_to_none=True)


def _apply_thermal_colormap(gray: np.ndarray) -> np.ndarray:
    """Map [0, 1] float array to RGB thermal colors (blue -> cyan -> yellow -> red)."""
    v = np.clip(gray, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1) * 255.0
    return rgb.astype(np.float32)
