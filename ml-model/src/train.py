"""Training, validation, optimization, mixed precision, and checkpoint management."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import ExperimentConfig
from .dataset import GastroEndoscopyDataset
from .model import (
    build_efficientnet_b0,
    count_parameters,
    save_checkpoint,
    set_backbone_trainable,
)
from .preprocessing import get_eval_transforms, get_train_transforms


def set_reproducible_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_compute_device() -> Tuple[torch.device, Dict[str, Any]]:
    """Detect CUDA GPU (e.g. Google Colab T4) or fall back cleanly to CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        info = {
            "device": "cuda",
            "gpu_name": props.name,
            "vram_gb": round(props.total_memory / (1024**3), 2),
            "cuda_version": torch.version.cuda,
        }
    else:
        device = torch.device("cpu")
        info = {"device": "cpu", "gpu_name": None, "vram_gb": 0.0, "cuda_version": None}
    return device, info


def compute_balanced_class_weights(
    train_df: pd.DataFrame,
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute balanced class weights strictly from the training split."""
    labels = train_df["label"].to_numpy(dtype=np.int64)
    present_classes = np.unique(labels)
    if len(present_classes) != num_classes:
        raise ValueError(
            f"Training split only contains classes {present_classes.tolist()}, "
            f"expected {num_classes} classes."
        )
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(num_classes),
        y=labels,
    )
    return torch.tensor(weights, dtype=torch.float32, device=device)


def create_dataloaders(
    splits: Dict[str, pd.DataFrame],
    config: ExperimentConfig,
    pin_memory: bool,
) -> Dict[str, DataLoader]:
    """Create PyTorch DataLoaders for train, validation, and test splits."""
    train_tf = get_train_transforms(
        image_size=config.image_size,
        mean=config.imagenet_mean,
        std=config.imagenet_std,
    )
    eval_tf = get_eval_transforms(
        image_size=config.image_size,
        mean=config.imagenet_mean,
        std=config.imagenet_std,
    )

    train_ds = GastroEndoscopyDataset(splits["train"], transform=train_tf)
    val_ds = GastroEndoscopyDataset(splits["val"], transform=eval_tf)
    test_ds = GastroEndoscopyDataset(splits["test"], transform=eval_tf)

    generator = torch.Generator()
    generator.manual_seed(config.random_seed)

    return {
        "train": DataLoader(
            train_ds,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=pin_memory,
            generator=generator,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=pin_memory,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=pin_memory,
        ),
    }


def _create_grad_scaler(use_amp: bool) -> Any:
    """Create a GradScaler compatible across PyTorch 2.x releases."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)


def _autocast_context(use_amp: bool, device_type: str) -> Any:
    """Return an autocast context manager compatible across PyTorch 2.x releases."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device_type, enabled=use_amp)
    return torch.cuda.amp.autocast(enabled=use_amp)


def _run_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer],
    scaler: Optional[Any],
    use_amp: bool,
    desc: str,
) -> Dict[str, float]:
    """Execute one training or validation epoch and return loss, accuracy, and macro F1."""
    is_train = optimizer is not None
    model.train(mode=is_train)

    total_loss = 0.0
    total_samples = 0
    all_preds: List[int] = []
    all_targets: List[int] = []

    iterator = tqdm(loader, desc=desc, leave=False)
    for images, targets in iterator:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with _autocast_context(use_amp=use_amp, device_type=device.type):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.detach().cpu().tolist())
        all_targets.extend(targets.detach().cpu().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    correct = sum(int(p == t) for p, t in zip(all_preds, all_targets))
    accuracy = correct / max(total_samples, 1)
    macro_f1 = float(
        f1_score(all_targets, all_preds, average="macro", zero_division=0)
    )
    return {"loss": avg_loss, "accuracy": accuracy, "macro_f1": macro_f1}


def train_model(
    splits: Dict[str, pd.DataFrame],
    config: ExperimentConfig,
    checkpoint_filename: str = "best_efficientnet_b0.pt",
) -> Dict[str, Any]:
    """Run two-phase transfer learning (head warmup + fine-tuning) with early stopping.

    Saves the best checkpoint (lowest validation loss, tie-broken by validation
    macro F1 / accuracy) and full training history outside GitHub.
    """
    config.validate()
    set_reproducible_seed(config.random_seed)

    device, device_info = get_compute_device()
    use_amp = bool(config.use_mixed_precision and device.type == "cuda")

    dataloaders = create_dataloaders(
        splits=splits,
        config=config,
        pin_memory=(device.type == "cuda"),
    )

    num_classes = len(config.target_classes)
    class_to_idx = {name: idx for idx, name in enumerate(config.target_classes)}

    model = build_efficientnet_b0(
        num_classes=num_classes,
        pretrained=True,
        dropout_rate=config.dropout_rate,
    ).to(device)

    class_weights = (
        compute_balanced_class_weights(splits["train"], num_classes, device)
        if config.use_class_weights
        else None
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scaler = _create_grad_scaler(use_amp=use_amp)

    history: Dict[str, List[float]] = {
        "epoch": [],
        "phase": [],
        "lr": [],
        "train_loss": [],
        "train_accuracy": [],
        "train_macro_f1": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_macro_f1": [],
    }

    checkpoint_dir = Path(config.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / checkpoint_filename

    best_val_loss = float("inf")
    best_val_metrics: Dict[str, Any] = {}
    epochs_without_improvement = 0

    # Phase 1 setup: train classifier head with frozen backbone
    if config.warmup_epochs > 0:
        set_backbone_trainable(model, trainable=False)
        optimizer = AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config.head_learning_rate,
            weight_decay=config.weight_decay,
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=max(config.warmup_epochs, 1))
    else:
        set_backbone_trainable(model, trainable=True)
        optimizer = AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=max(config.epochs, 1))

    start_time = time.time()

    for epoch in range(1, config.epochs + 1):
        # Transition from Phase 1 (classifier head) -> Phase 2 (fine-tuning)
        if config.warmup_epochs > 0 and epoch == config.warmup_epochs + 1:
            set_backbone_trainable(model, trainable=True)
            fine_tune_epochs = config.epochs - config.warmup_epochs
            optimizer = AdamW(
                [
                    {"params": model.features.parameters(), "lr": config.learning_rate},
                    {
                        "params": model.classifier.parameters(),
                        "lr": config.learning_rate * 2.0,
                    },
                ],
                weight_decay=config.weight_decay,
            )
            scheduler = CosineAnnealingLR(
                optimizer, T_max=max(fine_tune_epochs, 1), eta_min=1e-6
            )
            # Reset early-stopping counter at fine-tuning transition so full backbone
            # adaptation gets a fair patience window.
            epochs_without_improvement = 0

        phase_name = (
            "head_warmup" if epoch <= config.warmup_epochs else "fine_tune"
        )
        current_lr = float(optimizer.param_groups[0]["lr"])

        train_metrics = _run_one_epoch(
            model=model,
            loader=dataloaders["train"],
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=use_amp,
            desc=f"Epoch {epoch}/{config.epochs} [{phase_name}] Train",
        )
        val_metrics = _run_one_epoch(
            model=model,
            loader=dataloaders["val"],
            criterion=criterion,
            device=device,
            optimizer=None,
            scaler=None,
            use_amp=use_amp,
            desc=f"Epoch {epoch}/{config.epochs} [{phase_name}] Val",
        )
        scheduler.step()

        history["epoch"].append(epoch)
        history["phase"].append(phase_name)
        history["lr"].append(current_lr)
        history["train_loss"].append(train_metrics["loss"])
        history["train_accuracy"].append(train_metrics["accuracy"])
        history["train_macro_f1"].append(train_metrics["macro_f1"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["val_macro_f1"].append(val_metrics["macro_f1"])

        print(
            f"Epoch {epoch:02d}/{config.epochs:02d} ({phase_name}) | "
            f"lr={current_lr:.2e} | "
            f"train_loss={train_metrics['loss']:.4f}, train_acc={train_metrics['accuracy']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f}, val_acc={val_metrics['accuracy']:.4f}, "
            f"val_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["loss"] < best_val_loss - 1e-5:
            best_val_loss = val_metrics["loss"]
            epochs_without_improvement = 0
            best_val_metrics = {
                "best_epoch": epoch,
                "best_phase": phase_name,
                "val_loss": float(val_metrics["loss"]),
                "val_accuracy": float(val_metrics["accuracy"]),
                "val_macro_f1": float(val_metrics["macro_f1"]),
            }
            save_checkpoint(
                checkpoint_path=checkpoint_path,
                model=model,
                class_names=config.target_classes,
                class_to_idx=class_to_idx,
                image_size=config.image_size,
                normalization_mean=config.imagenet_mean,
                normalization_std=config.imagenet_std,
                architecture=config.architecture,
                training_config=config.to_dict(),
                best_val_metrics=best_val_metrics,
                history=history,
            )
            print(f"  -> Saved improved checkpoint to {checkpoint_path}")
        else:
            epochs_without_improvement += 1
            if (
                epoch > config.warmup_epochs
                and epochs_without_improvement >= config.early_stopping_patience
            ):
                print(
                    f"Early stopping triggered at epoch {epoch} after "
                    f"{epochs_without_improvement} epochs without val_loss improvement."
                )
                break

    elapsed_sec = round(time.time() - start_time, 2)
    history_path = checkpoint_dir / "training_history.json"
    summary_payload = {
        "device_info": device_info,
        "mixed_precision_enabled": use_amp,
        "parameter_counts": count_parameters(model),
        "class_weights": class_weights.detach().cpu().tolist()
        if class_weights is not None
        else None,
        "best_val_metrics": best_val_metrics,
        "checkpoint_path": str(checkpoint_path),
        "elapsed_seconds": elapsed_sec,
        "history": history,
    }
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    return summary_payload
