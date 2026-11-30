"""Test-set evaluation metrics and visualization helpers for Blockchain Gastro AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .dataset import GastroEndoscopyDataset
from .model import get_checkpoint_preprocessing_params, load_checkpoint
from .preprocessing import get_eval_transforms


def evaluate_model_on_test(
    model_checkpoint: Union[str, Path, Dict[str, Any]],
    test_df: pd.DataFrame,
    batch_size: int = 32,
    num_workers: int = 2,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Evaluate a saved checkpoint on the untouched test DataFrame.

    Computes accuracy, balanced accuracy, macro/weighted precision/recall/F1,
    per-class metrics, confusion matrix, classification report, and multiclass ROC-AUC.
    """
    if test_df.empty:
        raise ValueError("test_df cannot be empty.")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, checkpoint = load_checkpoint(model_checkpoint, device=device)
    class_names: List[str] = list(checkpoint["class_names"])
    image_size, mean, std = get_checkpoint_preprocessing_params(checkpoint)

    eval_tf = get_eval_transforms(image_size=image_size, mean=mean, std=std)
    test_dataset = GastroEndoscopyDataset(test_df, transform=eval_tf)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    all_targets: List[int] = []
    all_preds: List[int] = []
    all_probs: List[np.ndarray] = []

    model.eval()
    with torch.no_grad():
        for images, targets in tqdm(test_loader, desc="Evaluating test set"):
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_targets.extend(targets.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_probs.append(probs.cpu().numpy())

    y_true = np.array(all_targets, dtype=np.int64)
    y_pred = np.array(all_preds, dtype=np.int64)
    y_prob = np.vstack(all_probs)

    num_classes = len(class_names)
    labels_idx = list(range(num_classes))

    acc = float(accuracy_score(y_true, y_pred))
    balanced_acc = float(balanced_accuracy_score(y_true, y_pred))

    precision_per_cls, recall_per_cls, f1_per_cls, support_per_cls = (
        precision_recall_fscore_support(
            y_true, y_pred, labels=labels_idx, zero_division=0
        )
    )

    macro_precision = float(np.mean(precision_per_cls))
    macro_recall = float(np.mean(recall_per_cls))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            y_true, y_pred, average="weighted", zero_division=0
        )
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    roc_auc_ovr_macro: Optional[float] = None
    roc_auc_ovr_weighted: Optional[float] = None
    roc_auc_note: str = "Computed via One-vs-Rest (OvR)."
    try:
        unique_classes_present = np.unique(y_true)
        if len(unique_classes_present) == num_classes:
            roc_auc_ovr_macro = float(
                roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
            )
            roc_auc_ovr_weighted = float(
                roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")
            )
        else:
            roc_auc_note = (
                f"Multiclass ROC-AUC skipped: test split only contains "
                f"{len(unique_classes_present)} of {num_classes} classes."
            )
    except ValueError as exc:
        roc_auc_note = f"Multiclass ROC-AUC unavailable: {exc}"

    per_class_metrics = {
        cls_name: {
            "precision": float(precision_per_cls[i]),
            "recall": float(recall_per_cls[i]),
            "f1_score": float(f1_per_cls[i]),
            "support": int(support_per_cls[i]),
        }
        for i, cls_name in enumerate(class_names)
    }

    return {
        "num_test_samples": int(len(y_true)),
        "class_names": class_names,
        "accuracy": acc,
        "balanced_accuracy": balanced_acc,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
        "roc_auc_ovr_macro": roc_auc_ovr_macro,
        "roc_auc_ovr_weighted": roc_auc_ovr_weighted,
        "roc_auc_note": roc_auc_note,
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_text,
        "best_val_metrics": checkpoint.get("best_val_metrics", {}),
        "history": checkpoint.get("history", {}),
    }


def plot_training_curves(
    history: Dict[str, Sequence[float]],
    save_dir: Optional[Union[str, Path]] = None,
) -> Tuple[plt.Figure, plt.Figure]:
    """Plot separate Training/Validation Loss and Training/Validation Accuracy figures."""
    if not history or "train_loss" not in history or not history["train_loss"]:
        raise ValueError("Training history is empty; cannot plot training curves.")

    epochs = history.get("epoch") or list(range(1, len(history["train_loss"]) + 1))

    # Figure 1: Loss Curves
    fig_loss, ax_loss = plt.subplots(figsize=(8, 5))
    ax_loss.plot(epochs, history["train_loss"], marker="o", label="Training Loss")
    ax_loss.plot(epochs, history["val_loss"], marker="s", label="Validation Loss")
    ax_loss.set_title("Training and Validation Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.grid(True, linestyle="--", alpha=0.4)
    ax_loss.legend()
    fig_loss.tight_layout()

    # Figure 2: Accuracy Curves
    fig_acc, ax_acc = plt.subplots(figsize=(8, 5))
    ax_acc.plot(epochs, history["train_accuracy"], marker="o", label="Training Accuracy")
    ax_acc.plot(epochs, history["val_accuracy"], marker="s", label="Validation Accuracy")
    ax_acc.set_title("Training and Validation Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(0.0, 1.05)
    ax_acc.grid(True, linestyle="--", alpha=0.4)
    ax_acc.legend()
    fig_acc.tight_layout()

    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        fig_loss.savefig(out / "loss_curves.png", dpi=150, bbox_inches="tight")
        fig_acc.savefig(out / "accuracy_curves.png", dpi=150, bbox_inches="tight")

    return fig_loss, fig_acc


def plot_confusion_matrix_heatmap(
    cm: Union[np.ndarray, Sequence[Sequence[int]]],
    class_names: Sequence[str],
    normalize: bool = False,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot a confusion matrix heatmap with counts (and optional row normalization)."""
    cm_arr = np.asarray(cm, dtype=np.float64)
    if normalize:
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        plot_arr = np.divide(cm_arr, row_sums, where=row_sums != 0)
        fmt = ".2f"
        title = "Normalized Confusion Matrix (Test Set)"
    else:
        plot_arr = cm_arr.astype(int)
        fmt = "d"
        title = "Confusion Matrix (Test Set)"

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        plot_arr,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class (source)")
    fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")

    return fig


def plot_per_class_performance(
    per_class_metrics: Dict[str, Dict[str, float]],
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot a grouped bar chart of Precision, Recall, and F1-Score for each class."""
    classes = list(per_class_metrics.keys())
    precision_vals = [per_class_metrics[c]["precision"] for c in classes]
    recall_vals = [per_class_metrics[c]["recall"] for c in classes]
    f1_vals = [per_class_metrics[c]["f1_score"] for c in classes]

    x = np.arange(len(classes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width, precision_vals, width, label="Precision")
    ax.bar(x, recall_vals, width, label="Recall")
    ax.bar(x + width, f1_vals, width, label="F1-Score")

    ax.set_title("Per-Class Test Performance (Precision, Recall, F1-Score)")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")

    return fig
