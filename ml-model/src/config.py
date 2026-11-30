"""Configuration, constants, and path helpers for Blockchain Gastro AI."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Dataset Constants
# ---------------------------------------------------------------------------
DATASET_ID: str = "SimulaMet-HOST/Kvasir-VQA"
DATASET_SPLIT: str = "raw"
DATASET_URL: str = "https://huggingface.co/datasets/SimulaMet-HOST/Kvasir-VQA"
DATASET_DOCS_URL: str = "https://datasets.simula.no/kvasir-vqa/"
DATASET_LICENSE: str = "CC BY-NC 4.0"
DATASET_CITATION: str = (
    'Gautam et al., "Kvasir-VQA: A Text-Image Pair GI Tract Dataset", 2024. '
    "DOI: https://doi.org/10.1145/3689096.3689458"
)

REQUIRED_COLUMNS: Tuple[str, ...] = (
    "image",
    "source",
    "img_id",
    "question",
    "answer",
)

# All five categories present in Kvasir-VQA (Instrument excluded initially)
ALL_KVASIR_CLASSES: Tuple[str, ...] = (
    "Normal",
    "Polyps",
    "Esophagitis",
    "Ulcerative Colitis",
    "Instrument",
)

TARGET_CLASSES: List[str] = [
    "Normal",
    "Polyps",
    "Esophagitis",
    "Ulcerative Colitis",
]

EXCLUDED_CLASSES: List[str] = ["Instrument"]

CLASS_TO_IDX: Dict[str, int] = {
    name: idx for idx, name in enumerate(TARGET_CLASSES)
}
IDX_TO_CLASS: Dict[int, str] = {
    idx: name for idx, name in enumerate(TARGET_CLASSES)
}

# ---------------------------------------------------------------------------
# Preprocessing & Splitting Defaults
# ---------------------------------------------------------------------------
IMAGE_SIZE: int = 224
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15

# Use 300 images per class for initial dev/debugging; set to None for full run
MAX_IMAGES_PER_CLASS: Optional[int] = 300
RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Model & Training Defaults
# ---------------------------------------------------------------------------
MODEL_ARCHITECTURE: str = "efficientnet_b0"
BATCH_SIZE: int = 32
LEARNING_RATE: float = 0.0001
EPOCHS: int = 15
WARMUP_EPOCHS: int = 3
WEIGHT_DECAY: float = 1e-4
DROPOUT_RATE: float = 0.2
EARLY_STOPPING_PATIENCE: int = 5
USE_CLASS_WEIGHTS: bool = True
USE_MIXED_PRECISION: bool = True

# ---------------------------------------------------------------------------
# Runtime Storage Paths (kept outside the GitHub repository)
# ---------------------------------------------------------------------------
COLAB_DEFAULT_DATA_DIR: str = "/content/gastro_data"
COLAB_DEFAULT_CHECKPOINT_DIR: str = "/content/checkpoints"


def is_colab_environment() -> bool:
    """Return True when running inside Google Colab."""
    return "COLAB_RELEASE_TAG" in os.environ or Path("/content").exists()


def get_default_data_dir() -> Path:
    """Return the temporary local/Colab directory for streamed images & splits."""
    env_dir = os.environ.get("GASTRO_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    if is_colab_environment():
        return Path(COLAB_DEFAULT_DATA_DIR)
    return Path.cwd() / "tmp_gastro_data"


def get_default_checkpoint_dir() -> Path:
    """Return the directory for saved model checkpoints outside GitHub."""
    env_dir = os.environ.get("GASTRO_CHECKPOINT_DIR")
    if env_dir:
        return Path(env_dir)
    if is_colab_environment():
        return Path(COLAB_DEFAULT_CHECKPOINT_DIR)
    return Path.cwd() / "tmp_checkpoints"


@dataclass
class ExperimentConfig:
    """Serializable configuration for dataset extraction, training, and eval."""

    dataset_id: str = DATASET_ID
    dataset_split: str = DATASET_SPLIT
    target_classes: List[str] = field(default_factory=lambda: list(TARGET_CLASSES))
    excluded_classes: List[str] = field(default_factory=lambda: list(EXCLUDED_CLASSES))
    max_images_per_class: Optional[int] = MAX_IMAGES_PER_CLASS
    sampling_strategy: str = "reservoir"  # "reservoir" or "early_stop"

    image_size: int = IMAGE_SIZE
    imagenet_mean: Tuple[float, float, float] = IMAGENET_MEAN
    imagenet_std: Tuple[float, float, float] = IMAGENET_STD

    train_ratio: float = TRAIN_RATIO
    val_ratio: float = VAL_RATIO
    test_ratio: float = TEST_RATIO
    random_seed: int = RANDOM_SEED

    architecture: str = MODEL_ARCHITECTURE
    batch_size: int = BATCH_SIZE
    learning_rate: float = LEARNING_RATE
    head_learning_rate: float = 0.001
    epochs: int = EPOCHS
    warmup_epochs: int = WARMUP_EPOCHS
    weight_decay: float = WEIGHT_DECAY
    dropout_rate: float = DROPOUT_RATE
    early_stopping_patience: int = EARLY_STOPPING_PATIENCE
    use_class_weights: bool = USE_CLASS_WEIGHTS
    use_mixed_precision: bool = USE_MIXED_PRECISION
    num_workers: int = 2

    data_dir: str = field(default_factory=lambda: str(get_default_data_dir()))
    checkpoint_dir: str = field(
        default_factory=lambda: str(get_default_checkpoint_dir())
    )

    def validate(self) -> None:
        """Validate configuration invariants."""
        ratio_sum = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(ratio_sum - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {ratio_sum:.4f}"
            )
        if self.max_images_per_class is not None and self.max_images_per_class <= 0:
            raise ValueError("max_images_per_class must be positive or None.")
        if self.sampling_strategy not in {"reservoir", "early_stop"}:
            raise ValueError(
                "sampling_strategy must be 'reservoir' or 'early_stop'."
            )
        if self.epochs <= 0 or self.batch_size <= 0 or self.learning_rate <= 0:
            raise ValueError("epochs, batch_size, and learning_rate must be > 0.")
        if self.warmup_epochs < 0 or self.warmup_epochs >= self.epochs:
            raise ValueError(
                "warmup_epochs must be >= 0 and strictly less than epochs."
            )
        if len(self.target_classes) < 2:
            raise ValueError("At least two target classes are required.")

    def to_dict(self) -> Dict[str, object]:
        """Convert configuration to a JSON-serializable dictionary."""
        return asdict(self)
