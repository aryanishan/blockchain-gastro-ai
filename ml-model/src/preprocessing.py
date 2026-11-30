"""Image validation, quality checks, and PyTorch transforms for endoscopic images."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageStat, UnidentifiedImageError
from torchvision import transforms

from .config import IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE


@dataclass
class ImageQualityReport:
    """Result of validating and inspecting a single endoscopic image."""

    is_valid: bool
    width: int
    height: int
    mode: str
    image_format: Optional[str]
    min_pixel_std: float
    error: Optional[str] = None


def validate_and_convert_rgb(
    image_input: Union[Image.Image, str, Path],
    min_size: int = 16,
    min_std_threshold: float = 1.0,
) -> Tuple[Optional[Image.Image], ImageQualityReport]:
    """Validate an image (or path), check for corruption/blank frames, and convert to RGB.

    Args:
        image_input: PIL Image instance or path to an image file on disk.
        min_size: Minimum acceptable width and height in pixels.
        min_std_threshold: Minimum channel standard deviation to reject blank frames.

    Returns:
        Tuple of (rgb_pil_image_or_None, ImageQualityReport).
    """
    img_format: Optional[str] = None
    orig_mode: str = "UNKNOWN"

    try:
        if isinstance(image_input, (str, Path)):
            path = Path(image_input)
            if not path.is_file():
                return None, ImageQualityReport(
                    is_valid=False,
                    width=0,
                    height=0,
                    mode=orig_mode,
                    image_format=None,
                    min_pixel_std=0.0,
                    error=f"Image file not found: {path}",
                )
            with Image.open(path) as probe:
                img_format = probe.format
                probe.verify()
            with Image.open(path) as loaded:
                loaded.load()
                img_format = loaded.format or img_format
                orig_mode = loaded.mode
                img = loaded.copy()
        elif isinstance(image_input, Image.Image):
            img_format = image_input.format
            orig_mode = image_input.mode
            image_input.load()
            img = image_input.copy()
        else:
            return None, ImageQualityReport(
                is_valid=False,
                width=0,
                height=0,
                mode=orig_mode,
                image_format=None,
                min_pixel_std=0.0,
                error=f"Unsupported image input type: {type(image_input).__name__}",
            )

        width, height = img.size
        if width < min_size or height < min_size:
            return None, ImageQualityReport(
                is_valid=False,
                width=width,
                height=height,
                mode=orig_mode,
                image_format=img_format,
                min_pixel_std=0.0,
                error=f"Image dimensions ({width}x{height}) below minimum {min_size}px.",
            )

        rgb_img = img.convert("RGB")
        stat = ImageStat.Stat(rgb_img)
        min_std = float(min(stat.stddev)) if stat.stddev else 0.0
        if not np.isfinite(min_std) or min_std < min_std_threshold:
            return None, ImageQualityReport(
                is_valid=False,
                width=width,
                height=height,
                mode=orig_mode,
                image_format=img_format,
                min_pixel_std=min_std,
                error=(
                    f"Degenerate/blank image detected (min channel std={min_std:.4f})."
                ),
            )

        return rgb_img, ImageQualityReport(
            is_valid=True,
            width=width,
            height=height,
            mode=orig_mode,
            image_format=img_format,
            min_pixel_std=min_std,
            error=None,
        )

    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        return None, ImageQualityReport(
            is_valid=False,
            width=0,
            height=0,
            mode=orig_mode,
            image_format=img_format,
            min_pixel_std=0.0,
            error=f"Corrupted or unreadable image: {exc}",
        )


def get_train_transforms(
    image_size: int = IMAGE_SIZE,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Build training image transformations with endoscopy-safe augmentations.

    Avoids aggressive hue shifts that could distort mucosal erythema/inflammation cues.
    """
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def get_eval_transforms(
    image_size: int = IMAGE_SIZE,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Build deterministic validation, testing, and inference transforms."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def denormalize_image_tensor(
    tensor: Any,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """Convert a normalized CHW PyTorch tensor back into a displayable HWC uint8 array."""
    arr = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    mean_arr = np.array(mean, dtype=np.float32)
    std_arr = np.array(std, dtype=np.float32)
    arr = (arr * std_arr) + mean_arr
    arr = np.clip(arr, 0.0, 1.0)
    return (arr * 255.0).astype(np.uint8)


def inspect_saved_dataset_quality(manifest_records: Any) -> Dict[str, Any]:
    """Run quality checks across a manifest DataFrame or list of record dicts.

    Verifies every referenced image file exists, loads cleanly as RGB, and summarizes
    dimensions, modes, and any corrupted files.
    """
    import pandas as pd

    df = (
        manifest_records
        if isinstance(manifest_records, pd.DataFrame)
        else pd.DataFrame(manifest_records)
    )
    widths = []
    heights = []
    modes: Dict[str, int] = {}
    formats: Dict[str, int] = {}
    corrupted = []

    for row in df.itertuples(index=False):
        img_path = getattr(row, "image_path")
        img_id = getattr(row, "img_id", str(img_path))
        rgb_img, report = validate_and_convert_rgb(img_path)
        if not report.is_valid or rgb_img is None:
            corrupted.append({"img_id": img_id, "image_path": img_path, "error": report.error})
        else:
            widths.append(report.width)
            heights.append(report.height)
            modes[report.mode] = modes.get(report.mode, 0) + 1
            fmt = report.image_format or "UNKNOWN"
            formats[fmt] = formats.get(fmt, 0) + 1

    return {
        "total_checked": len(df),
        "valid_count": len(widths),
        "corrupted_count": len(corrupted),
        "corrupted_records": corrupted,
        "width_min": int(min(widths)) if widths else 0,
        "width_max": int(max(widths)) if widths else 0,
        "height_min": int(min(heights)) if heights else 0,
        "height_max": int(max(heights)) if heights else 0,
        "modes": modes,
        "formats": formats,
    }
