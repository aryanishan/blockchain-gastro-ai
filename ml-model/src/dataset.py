"""Hugging Face streaming, schema validation, deduplication, and leakage-free splitting."""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from .config import (
    CLASS_TO_IDX,
    DATASET_ID,
    DATASET_SPLIT,
    RANDOM_SEED,
    REQUIRED_COLUMNS,
    TARGET_CLASSES,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from .preprocessing import validate_and_convert_rgb


class StreamingDatasetError(RuntimeError):
    """Raised when Kvasir-VQA streaming fails or schema validation fails."""


def _slugify_label(label: str) -> str:
    """Convert a class label into a filesystem-safe lowercase directory slug."""
    return re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_")


def load_kvasir_vqa_stream(
    dataset_id: str = DATASET_ID,
    split: str = DATASET_SPLIT,
) -> Any:
    """Load SimulaMet-HOST/Kvasir-VQA strictly in streaming mode.

    Never falls back to non-streaming full dataset download if streaming fails.
    Note: Hugging Face streaming still transfers shard bytes over the network as rows
    are iterated, while avoiding downloading or materializing the full 1.55 GB
    dataset on disk upfront.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise StreamingDatasetError(
            "The 'datasets' library is required. Install ml-model/requirements.txt."
        ) from exc

    try:
        stream = load_dataset(dataset_id, split=split, streaming=True)
    except Exception as exc:
        raise StreamingDatasetError(
            f"Failed to open streaming handle for '{dataset_id}' (split='{split}'). "
            "Full dataset fallback is intentionally disabled to avoid downloading "
            "the 1.55 GB archive. Check internet connectivity, Hugging Face Hub "
            f"availability, or authentication if needed. Original error: {exc}"
        ) from exc

    return stream


def validate_stream_schema(stream: Any) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Inspect and validate dataset features and the first sample record.

    Returns:
        Tuple of (feature_types_dict, first_sample_summary_dict).
    """
    features = getattr(stream, "features", None)
    feature_map: Dict[str, str] = {}
    if features is not None:
        feature_map = {k: repr(v) for k, v in features.items()}
        missing = [col for col in REQUIRED_COLUMNS if col not in features]
        if missing:
            raise StreamingDatasetError(
                f"Dataset schema missing expected columns {missing}. "
                f"Available features: {list(features.keys())}"
            )

    iterator = iter(stream)
    try:
        first_record = next(iterator)
    except StopIteration as exc:
        raise StreamingDatasetError("Streamed dataset returned zero records.") from exc

    missing_in_row = [col for col in REQUIRED_COLUMNS if col not in first_record]
    if missing_in_row:
        raise StreamingDatasetError(
            f"First streamed record is missing required keys {missing_in_row}. "
            f"Actual keys: {list(first_record.keys())}"
        )

    if not feature_map:
        feature_map = {k: type(v).__name__ for k, v in first_record.items()}

    img_obj = first_record["image"]
    img_info = (
        {"size": img_obj.size, "mode": img_obj.mode, "format": img_obj.format}
        if isinstance(img_obj, Image.Image)
        else {"type": type(img_obj).__name__}
    )

    sample_summary = {
        "img_id": first_record["img_id"],
        "source": first_record["source"],
        "question": first_record["question"],
        "answer": first_record["answer"],
        "image_info": img_info,
    }
    return feature_map, sample_summary


def explore_stream_metadata(
    stream: Any,
    max_rows: Optional[int] = None,
    inspect_image_sample_limit: int = 200,
) -> Dict[str, Any]:
    """Stream Kvasir-VQA rows to compute source distribution, unique img_ids, and image stats.

    Args:
        stream: Streaming IterableDataset from `load_kvasir_vqa_stream`.
        max_rows: Optional cap on QA rows scanned (None scans the entire stream).
        inspect_image_sample_limit: Number of unique images to inspect for dimensions/formats.
    """
    total_rows = 0
    row_source_counts: Counter[str] = Counter()
    img_id_to_source: Dict[str, str] = {}
    img_id_row_counts: Counter[str] = Counter()
    conflicting_sources: List[Tuple[str, str, str]] = []
    image_dimensions: Counter[Tuple[int, int]] = Counter()
    image_formats: Counter[str] = Counter()
    image_modes: Counter[str] = Counter()
    sample_records: List[Dict[str, Any]] = []

    iterator: Iterable[Dict[str, Any]] = iter(stream)
    progress = tqdm(iterator, desc="Streaming Kvasir-VQA metadata", unit="rows")

    for row in progress:
        total_rows += 1
        img_id = str(row["img_id"])
        source = str(row["source"]).strip()

        row_source_counts[source] += 1
        img_id_row_counts[img_id] += 1

        if img_id in img_id_to_source and img_id_to_source[img_id] != source:
            conflicting_sources.append((img_id, img_id_to_source[img_id], source))
        else:
            img_id_to_source[img_id] = source

        if len(sample_records) < 5:
            img = row["image"]
            sample_records.append(
                {
                    "img_id": img_id,
                    "source": source,
                    "question": row["question"],
                    "answer": row["answer"],
                    "image_size": getattr(img, "size", None),
                    "image_mode": getattr(img, "mode", None),
                }
            )

        if len(img_id_to_source) <= inspect_image_sample_limit and img_id_row_counts[img_id] == 1:
            img = row["image"]
            if isinstance(img, Image.Image):
                image_dimensions[img.size] += 1
                image_formats[str(img.format or "PIL_IN_MEMORY")] += 1
                image_modes[str(img.mode)] += 1

        if max_rows is not None and total_rows >= max_rows:
            break

    unique_source_counts: Counter[str] = Counter(img_id_to_source.values())
    duplicate_img_ids = sum(1 for c in img_id_row_counts.values() if c > 1)

    return {
        "total_qa_rows_scanned": total_rows,
        "unique_image_count": len(img_id_to_source),
        "duplicate_img_id_count": duplicate_img_ids,
        "qa_rows_per_source": dict(row_source_counts),
        "unique_images_per_source": dict(unique_source_counts),
        "unique_sources": sorted(unique_source_counts.keys()),
        "conflicting_source_labels": conflicting_sources,
        "sample_image_dimensions": {
            f"{w}x{h}": count for (w, h), count in image_dimensions.most_common(15)
        },
        "sample_image_formats": dict(image_formats),
        "sample_image_modes": dict(image_modes),
        "sample_records": sample_records,
    }


def extract_deduplicated_images(
    output_dir: str | Path,
    target_classes: Sequence[str] = TARGET_CLASSES,
    max_images_per_class: Optional[int] = 300,
    sampling_strategy: str = "reservoir",
    random_seed: int = RANDOM_SEED,
    dataset_id: str = DATASET_ID,
    dataset_split: str = DATASET_SPLIT,
    image_ext: str = "jpg",
    jpeg_quality: int = 95,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Stream Kvasir-VQA, deduplicate by img_id, validate images, and save locally.

    Only saves the selected target-class images to `output_dir/images/<class_slug>/`.
    Excludes non-target classes (e.g., Instrument).

    Args:
        output_dir: Local/Colab directory outside GitHub (e.g. /content/gastro_data).
        target_classes: List of exact `source` labels to include.
        max_images_per_class: Max unique images per class (None for full dataset).
        sampling_strategy: "reservoir" (seeded uniform sampling per class) or
            "early_stop" (stops streaming as soon as every class reaches quota).
        random_seed: Seed for reproducible reservoir sampling.
        dataset_id: Hugging Face dataset ID.
        dataset_split: Dataset split name.
        image_ext: Image extension to write ("jpg" or "png").
        jpeg_quality: Quality when saving JPEG images.

    Returns:
        Tuple of (manifest_DataFrame, extraction_summary_dict).
    """
    if sampling_strategy not in {"reservoir", "early_stop"}:
        raise ValueError("sampling_strategy must be 'reservoir' or 'early_stop'.")

    out_path = Path(output_dir)
    images_root = out_path / "images"
    images_root.mkdir(parents=True, exist_ok=True)

    target_set = set(target_classes)
    class_to_idx = {name: idx for idx, name in enumerate(target_classes)}
    rng = random.Random(random_seed)

    stream = load_kvasir_vqa_stream(dataset_id=dataset_id, split=dataset_split)
    validate_stream_schema(stream)

    seen_img_ids: set[str] = set()
    observed_sources: Counter[str] = Counter()
    skipped_sources: Counter[str] = Counter()
    corrupted_skipped: List[Dict[str, str]] = []
    qa_rows_seen = 0

    # Per-class reservoir of saved metadata dicts
    reservoirs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    valid_seen_per_class: Counter[str] = Counter()

    def _save_image(rgb_img: Image.Image, source: str, img_id: str) -> Path:
        class_dir = images_root / _slugify_label(source)
        class_dir.mkdir(parents=True, exist_ok=True)
        safe_id = re.sub(r"[^a-zA-Z0-9._-]+", "_", img_id)
        save_path = class_dir / f"{safe_id}.{image_ext}"
        if image_ext.lower() in {"jpg", "jpeg"}:
            rgb_img.save(save_path, format="JPEG", quality=jpeg_quality)
        else:
            rgb_img.save(save_path)
        return save_path

    progress = tqdm(iter(stream), desc="Extracting deduplicated images", unit="rows")
    for row in progress:
        qa_rows_seen += 1
        img_id = str(row["img_id"]).strip()
        source = str(row["source"]).strip()
        observed_sources[source] += 1

        if img_id in seen_img_ids:
            continue
        seen_img_ids.add(img_id)

        if source not in target_set:
            skipped_sources[source] += 1
            continue

        rgb_img, report = validate_and_convert_rgb(row["image"])
        if not report.is_valid or rgb_img is None:
            corrupted_skipped.append(
                {
                    "img_id": img_id,
                    "source": source,
                    "error": report.error or "Unknown validation error",
                }
            )
            continue

        valid_seen_per_class[source] += 1
        seen_count = valid_seen_per_class[source]

        record_base = {
            "img_id": img_id,
            "source": source,
            "label": class_to_idx[source],
            "orig_width": report.width,
            "orig_height": report.height,
            "orig_mode": report.mode,
            "orig_format": report.image_format or "UNKNOWN",
        }

        if max_images_per_class is None or len(reservoirs[source]) < max_images_per_class:
            saved_path = _save_image(rgb_img, source, img_id)
            record_base["image_path"] = str(saved_path)
            reservoirs[source].append(record_base)
        elif sampling_strategy == "reservoir":
            replace_idx = rng.randint(0, seen_count - 1)
            if replace_idx < max_images_per_class:
                old_record = reservoirs[source][replace_idx]
                old_path = Path(old_record["image_path"])
                if old_path.exists():
                    old_path.unlink()
                saved_path = _save_image(rgb_img, source, img_id)
                record_base["image_path"] = str(saved_path)
                reservoirs[source][replace_idx] = record_base

        if (
            sampling_strategy == "early_stop"
            and max_images_per_class is not None
            and all(len(reservoirs[c]) >= max_images_per_class for c in target_classes)
        ):
            break

    missing_classes = [c for c in target_classes if len(reservoirs[c]) == 0]
    if missing_classes:
        raise StreamingDatasetError(
            f"No valid images were extracted for target classes: {missing_classes}. "
            f"Observed source values in stream were: {sorted(observed_sources.keys())}"
        )

    records: List[Dict[str, Any]] = []
    for cls_name in target_classes:
        records.extend(reservoirs[cls_name])

    manifest_df = pd.DataFrame(records)
    # Deterministic row ordering before splitting
    manifest_df = manifest_df.sort_values(by=["label", "img_id"]).reset_index(drop=True)

    # Assert strict img_id uniqueness
    if manifest_df["img_id"].duplicated().any():
        raise AssertionError("Duplicate img_id values detected after deduplication!")

    manifest_path = out_path / "deduplicated_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)

    summary = {
        "qa_rows_streamed": qa_rows_seen,
        "unique_img_ids_encountered": len(seen_img_ids),
        "excluded_unique_images": dict(skipped_sources),
        "corrupted_images_skipped": len(corrupted_skipped),
        "corrupted_details": corrupted_skipped,
        "selected_per_class": {c: len(reservoirs[c]) for c in target_classes},
        "total_selected_images": len(manifest_df),
        "sampling_strategy": sampling_strategy,
        "max_images_per_class": max_images_per_class,
        "random_seed": random_seed,
        "manifest_path": str(manifest_path),
    }
    with open(out_path / "extraction_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return manifest_df, summary


def create_stratified_splits(
    manifest_df: pd.DataFrame,
    output_dir: str | Path,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    random_seed: int = RANDOM_SEED,
    target_classes: Sequence[str] = TARGET_CLASSES,
) -> Dict[str, pd.DataFrame]:
    """Perform deduplicated, stratified 70/15/15 train/val/test splitting.

    Note: Splitting by `img_id` prevents question-answer row leakage across splits,
    but does not guarantee patient-level separation because Kvasir-VQA does not
    provide patient identifiers.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    if manifest_df.empty:
        raise ValueError("Cannot split an empty manifest DataFrame.")

    if manifest_df["img_id"].duplicated().any():
        raise ValueError(
            "manifest_df contains duplicate img_id values. Deduplicate before splitting."
        )

    train_df, temp_df = train_test_split(
        manifest_df,
        test_size=(val_ratio + test_ratio),
        stratify=manifest_df["label"],
        random_state=random_seed,
    )

    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["label"],
        random_state=random_seed,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Strict zero-overlap assertions
    train_ids = set(train_df["img_id"])
    val_ids = set(val_df["img_id"])
    test_ids = set(test_df["img_id"])
    if not (
        train_ids.isdisjoint(val_ids)
        and train_ids.isdisjoint(test_ids)
        and val_ids.isdisjoint(test_ids)
    ):
        raise AssertionError("Image ID leakage detected between dataset splits!")

    splits_dir = Path(output_dir) / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(splits_dir / "train_manifest.csv", index=False)
    val_df.to_csv(splits_dir / "val_manifest.csv", index=False)
    test_df.to_csv(splits_dir / "test_manifest.csv", index=False)

    class_to_idx = {name: idx for idx, name in enumerate(target_classes)}
    idx_to_class = {str(idx): name for idx, name in enumerate(target_classes)}
    mapping_payload = {
        "class_names": list(target_classes),
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "random_seed": random_seed,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "counts": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "leakage_note": (
            "Deduplicated by img_id prior to stratified splitting to prevent QA-row "
            "leakage. Patient-level separation cannot be guaranteed because patient "
            "identifiers are not provided in Kvasir-VQA."
        ),
    }
    with open(splits_dir / "class_mapping.json", "w", encoding="utf-8") as f:
        json.dump(mapping_payload, f, indent=2)

    return {"train": train_df, "val": val_df, "test": test_df}


def load_saved_splits(data_dir: str | Path) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    """Load saved train/val/test manifest CSVs and class_mapping.json from data_dir."""
    splits_dir = Path(data_dir) / "splits"
    required = [
        splits_dir / "train_manifest.csv",
        splits_dir / "val_manifest.csv",
        splits_dir / "test_manifest.csv",
        splits_dir / "class_mapping.json",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing split files: {missing}. Run Notebook 02 (image preprocessing) first."
        )

    splits = {
        "train": pd.read_csv(splits_dir / "train_manifest.csv"),
        "val": pd.read_csv(splits_dir / "val_manifest.csv"),
        "test": pd.read_csv(splits_dir / "test_manifest.csv"),
    }
    with open(splits_dir / "class_mapping.json", "r", encoding="utf-8") as f:
        mapping = json.load(f)

    # Verify zero overlap on load as well
    train_ids = set(splits["train"]["img_id"])
    val_ids = set(splits["val"]["img_id"])
    test_ids = set(splits["test"]["img_id"])
    if not (
        train_ids.isdisjoint(val_ids)
        and train_ids.isdisjoint(test_ids)
        and val_ids.isdisjoint(test_ids)
    ):
        raise AssertionError("Loaded split manifests contain overlapping img_id values!")

    return splits, mapping


class GastroEndoscopyDataset(Dataset):
    """PyTorch Dataset backed by a deduplicated split manifest DataFrame."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        transform: Optional[Any] = None,
    ) -> None:
        if manifest_df.empty:
            raise ValueError("manifest_df cannot be empty.")
        self.df = manifest_df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img_path = Path(str(row["image_path"]))
        label = int(row["label"])

        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")

        if self.transform is not None:
            tensor = self.transform(rgb_img)
        else:
            from torchvision import transforms

            tensor = transforms.ToTensor()(rgb_img)

        return tensor, label
