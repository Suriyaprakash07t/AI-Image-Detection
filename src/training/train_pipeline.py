from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from src.training.training_utils import evaluate_one_epoch, save_checkpoint, save_training_history, set_seed, train_one_epoch


def build_optimizer(model: nn.Module, lr: float = 1e-4, weight_decay: float = 1e-4) -> Optimizer:
    """Create a stable optimizer for CIFAKE binary classification experiments."""
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def run_training_pipeline(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: torch.device,
    epochs: int,
    output_dir: str | Path,
    seed: int = 42,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
) -> list[dict[str, Any]]:
    """Reusable training pipeline for classification models. Intended for training, not for test-set use."""
    set_seed(seed)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)
    best_val_loss = float("inf")
    best_checkpoint = Path(output_dir) / "best_model.pth"
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        train_loss, train_metrics, _ = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_metrics, val_confusion = evaluate_one_epoch(model, validation_loader, criterion, device)

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_accuracy": train_metrics["accuracy"],
            "train_precision": train_metrics["precision"],
            "train_recall": train_metrics["recall"],
            "train_f1": train_metrics["f1_score"],
            "val_accuracy": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1_score"],
            "val_confusion_matrix": val_confusion.tolist(),
        }
        history.append(epoch_record)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, epoch, epoch_record, best_checkpoint)

        checkpoint_path = Path(output_dir) / f"epoch_{epoch}.pth"
        save_checkpoint(model, optimizer, epoch, epoch_record, checkpoint_path)

    save_training_history(history, Path(output_dir) / "training_history.json")
    return history
