from __future__ import annotations

import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from src.data.cifake_dataset import CIFAKEDataset, class_distribution, find_image_files

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "cifake"
DEFAULT_SEED = 42


def build_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Create train and validation transforms suited for 32x32 CIFAKE images."""
    train_transform = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )

    return train_transform, val_transform


def split_train_validation(image_paths: list[Path], val_fraction: float = 0.2, seed: int = DEFAULT_SEED) -> tuple[list[Path], list[Path]]:
    """Randomly split the training set into train/validation while preserving reproducibility."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1.")

    shuffled_paths = image_paths.copy()
    random.Random(seed).shuffle(shuffled_paths)

    split_index = max(1, int(len(shuffled_paths) * (1 - val_fraction)))
    train_paths = shuffled_paths[:split_index]
    validation_paths = shuffled_paths[split_index:]

    return train_paths, validation_paths


def verify_class_distribution(train_paths: list[Path], val_paths: list[Path], test_paths: list[Path]) -> dict[str, dict[str, int]]:
    """Display and verify that each split contains REAL and FAKE samples."""
    train_counts = class_distribution(train_paths)
    val_counts = class_distribution(val_paths)
    test_counts = class_distribution(test_paths)

    print("Class distribution summary")
    print(f"  Train: {train_counts}")
    print(f"  Validation: {val_counts}")
    print(f"  Test: {test_counts}")

    for name, counts in {"train": train_counts, "validation": val_counts, "test": test_counts}.items():
        if counts["REAL"] == 0 or counts["FAKE"] == 0:
            raise ValueError(f"{name.capitalize()} split is missing one or more classes.")

    return {"train": train_counts, "validation": val_counts, "test": test_counts}


def build_cifake_dataloaders(
    batch_size: int = 64,
    val_fraction: float = 0.2,
    seed: int = DEFAULT_SEED,
    dataset_root: Path = DATASET_ROOT,
) -> dict[str, DataLoader | CIFAKEDataset]:
    """Create training, validation, and test loaders without touching the official test set."""
    train_dir = dataset_root / "train"
    test_dir = dataset_root / "test"

    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(
            f"Dataset folders not found. Expected training data in: {train_dir} and testing data in: {test_dir}"
        )

    train_real = find_image_files(train_dir / "REAL")
    train_fake = find_image_files(train_dir / "FAKE")
    test_real = find_image_files(test_dir / "REAL")
    test_fake = find_image_files(test_dir / "FAKE")

    if not train_real or not train_fake:
        raise FileNotFoundError("The training set is missing REAL or FAKE image folders.")
    if not test_real or not test_fake:
        raise FileNotFoundError("The official test set is missing REAL or FAKE image folders.")

    all_train_paths = train_real + train_fake
    train_paths, validation_paths = split_train_validation(all_train_paths, val_fraction=val_fraction, seed=seed)
    test_paths = test_real + test_fake

    train_counts = class_distribution(train_paths)
    validation_counts = class_distribution(validation_paths)
    test_counts = class_distribution(test_paths)

    if train_counts["REAL"] == 0 or train_counts["FAKE"] == 0:
        raise ValueError("Training split contains only one class.")
    if validation_counts["REAL"] == 0 or validation_counts["FAKE"] == 0:
        raise ValueError("Validation split contains only one class.")
    if test_counts["REAL"] == 0 or test_counts["FAKE"] == 0:
        raise ValueError("Official test set contains only one class.")

    train_transform, val_transform = build_transforms()

    train_dataset = CIFAKEDataset(train_paths, transform=train_transform)
    validation_dataset = CIFAKEDataset(validation_paths, transform=val_transform)
    test_dataset = CIFAKEDataset(test_paths, transform=val_transform)

    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )

    verify_class_distribution(train_paths, validation_paths, test_paths)

    return {
        "train_loader": train_loader,
        "validation_loader": validation_loader,
        "test_loader": test_loader,
        "train_dataset": train_dataset,
        "validation_dataset": validation_dataset,
        "test_dataset": test_dataset,
    }


if __name__ == "__main__":
    data = build_cifake_dataloaders(batch_size=64, val_fraction=0.2, seed=DEFAULT_SEED)
    print("\nPrepared dataloaders successfully.")
    print(f"Train batches: {len(data['train_loader'])}")
    print(f"Validation batches: {len(data['validation_loader'])}")
    print(f"Test batches: {len(data['test_loader'])}")
