"""Modular deep learning package for Blockchain Gastro AI."""

from __future__ import annotations

import importlib
from typing import Any

from .config import (
    ALL_KVASIR_CLASSES,
    BATCH_SIZE,
    CLASS_TO_IDX,
    DATASET_CITATION,
    DATASET_ID,
    DATASET_LICENSE,
    DATASET_SPLIT,
    EPOCHS,
    EXCLUDED_CLASSES,
    IDX_TO_CLASS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGE_SIZE,
    LEARNING_RATE,
    MAX_IMAGES_PER_CLASS,
    MODEL_ARCHITECTURE,
    RANDOM_SEED,
    TARGET_CLASSES,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
    ExperimentConfig,
    get_default_checkpoint_dir,
    get_default_data_dir,
    is_colab_environment,
)

_LAZY_EXPORTS = {
    # dataset.py
    "GastroEndoscopyDataset": "dataset",
    "StreamingDatasetError": "dataset",
    "create_stratified_splits": "dataset",
    "explore_stream_metadata": "dataset",
    "extract_deduplicated_images": "dataset",
    "load_kvasir_vqa_stream": "dataset",
    "load_saved_splits": "dataset",
    "validate_stream_schema": "dataset",
    # preprocessing.py
    "ImageQualityReport": "preprocessing",
    "denormalize_image_tensor": "preprocessing",
    "get_eval_transforms": "preprocessing",
    "get_train_transforms": "preprocessing",
    "inspect_saved_dataset_quality": "preprocessing",
    "validate_and_convert_rgb": "preprocessing",
    # model.py
    "build_efficientnet_b0": "model",
    "count_parameters": "model",
    "get_checkpoint_preprocessing_params": "model",
    "load_checkpoint": "model",
    "save_checkpoint": "model",
    "set_backbone_trainable": "model",
    # train.py
    "compute_balanced_class_weights": "train",
    "create_dataloaders": "train",
    "get_compute_device": "train",
    "set_reproducible_seed": "train",
    "train_model": "train",
    # evaluate.py
    "evaluate_model_on_test": "evaluate",
    "plot_confusion_matrix_heatmap": "evaluate",
    "plot_per_class_performance": "evaluate",
    "plot_training_curves": "evaluate",
    # predict.py
    "CLINICAL_DISCLAIMER": "predict",
    "predict_image": "predict",
}


def __getattr__(name: str) -> Any:
    """Lazily import heavy submodules (PyTorch, pandas, sklearn) on demand."""
    if name in _LAZY_EXPORTS:
        module = importlib.import_module(f".{_LAZY_EXPORTS[name]}", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALL_KVASIR_CLASSES",
    "BATCH_SIZE",
    "CLASS_TO_IDX",
    "CLINICAL_DISCLAIMER",
    "DATASET_CITATION",
    "DATASET_ID",
    "DATASET_LICENSE",
    "DATASET_SPLIT",
    "EPOCHS",
    "EXCLUDED_CLASSES",
    "ExperimentConfig",
    "GastroEndoscopyDataset",
    "IDX_TO_CLASS",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "IMAGE_SIZE",
    "ImageQualityReport",
    "LEARNING_RATE",
    "MAX_IMAGES_PER_CLASS",
    "MODEL_ARCHITECTURE",
    "RANDOM_SEED",
    "StreamingDatasetError",
    "TARGET_CLASSES",
    "TEST_RATIO",
    "TRAIN_RATIO",
    "VAL_RATIO",
    "build_efficientnet_b0",
    "compute_balanced_class_weights",
    "count_parameters",
    "create_dataloaders",
    "create_stratified_splits",
    "denormalize_image_tensor",
    "evaluate_model_on_test",
    "explore_stream_metadata",
    "extract_deduplicated_images",
    "get_checkpoint_preprocessing_params",
    "get_compute_device",
    "get_default_checkpoint_dir",
    "get_default_data_dir",
    "get_eval_transforms",
    "get_train_transforms",
    "inspect_saved_dataset_quality",
    "is_colab_environment",
    "load_checkpoint",
    "load_kvasir_vqa_stream",
    "load_saved_splits",
    "plot_confusion_matrix_heatmap",
    "plot_per_class_performance",
    "plot_training_curves",
    "predict_image",
    "save_checkpoint",
    "set_backbone_trainable",
    "set_reproducible_seed",
    "train_model",
    "validate_and_convert_rgb",
    "validate_stream_schema",
]
