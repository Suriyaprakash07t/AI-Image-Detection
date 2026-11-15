from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.training.metrics import summarize_epoch_metrics


def set_seed(seed: int = 42) -> None:
    """Set deterministic random behavior for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Prefer CUDA when available, otherwise fall back to CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, dict[str, float], np.ndarray]:
    """Train the model for one epoch and return loss plus metrics."""
    model.train()
    running_loss = 0.0
    all_targets: list[int] = []
    all_predictions: list[int] = []

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

        predictions = logits.argmax(dim=1).detach().cpu().tolist()
        all_predictions.extend(predictions)
        all_targets.extend(targets.detach().cpu().tolist())

    avg_loss = running_loss / len(loader.dataset)
    epoch_metrics = summarize_epoch_metrics(all_targets, all_predictions, num_classes=2)
    return avg_loss, epoch_metrics, epoch_metrics["confusion_matrix"]


def evaluate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict[str, float], np.ndarray]:
    """Run one validation or test evaluation pass without updating weights."""
    model.eval()
    running_loss = 0.0
    all_targets: list[int] = []
    all_predictions: list[int] = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            logits = model(inputs)
            loss = criterion(logits, targets)
            running_loss += loss.item() * inputs.size(0)

            predictions = logits.argmax(dim=1).detach().cpu().tolist()
            all_predictions.extend(predictions)
            all_targets.extend(targets.detach().cpu().tolist())

    avg_loss = running_loss / len(loader.dataset)
    epoch_metrics = summarize_epoch_metrics(all_targets, all_predictions, num_classes=2)
    return avg_loss, epoch_metrics, epoch_metrics["confusion_matrix"]


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict[str, Any],
    checkpoint_path: str | Path,
) -> None:
    """Save a model checkpoint including weights and training metadata."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
    }
    torch.save(checkpoint, checkpoint_path)


def save_training_history(history: list[dict[str, Any]], history_path: str | Path) -> None:
    """Save training history as JSON for later analysis and reporting."""
    history_path = Path(history_path)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
