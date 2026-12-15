
from __future__ import annotations

import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from src.data.cifake_dataset import (
    CIFAKEDataset,
    class_distribution,
    get_label_from_path,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = Path(
    "/kaggle/input/cifake-real-and-ai-generated-synthetic-images"
)

MANIFEST_PATH = PROJECT_ROOT / "results" / "dataset_splits" / "cifake_split_seed42.csv"

DEFAULT_SEED = 42
IMAGE_SIZE = 224

CNN_MEAN = (0.485, 0.456, 0.406)
CNN_STD = (0.229, 0.224, 0.225)

VIT_MEAN = (0.5, 0.5, 0.5)
VIT_STD = (0.5, 0.5, 0.5)


def build_transforms(model_type: str = "cnn"):
    """Build architecture-appropriate CIFAKE transformations."""

    model_type = model_type.lower()

    if model_type == "cnn":
        mean, std = CNN_MEAN, CNN_STD
    elif model_type == "vit":
        mean, std = VIT_MEAN, VIT_STD
    else:
        raise ValueError("model_type must be 'cnn' or 'vit'.")

    train_transform = transforms.Compose([
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    evaluation_transform = transforms.Compose([
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=InterpolationMode.BICUBIC,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    return train_transform, evaluation_transform


def load_manifest(
    dataset_root: Path = DATASET_ROOT,
    manifest_path: Path = MANIFEST_PATH,
):
    """Load and validate the fixed dataset split manifest."""

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Dataset manifest not found: {manifest_path}"
        )

    required_columns = {"path", "label", "split"}
    records = []

    with manifest_path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError("Manifest is missing required columns.")

        for row in reader:
            records.append(row)

    if not records:
        raise ValueError("Dataset manifest is empty.")

    seen_paths = set()
    split_paths = {"train": [], "validation": [], "test": []}

    for row in records:
        relative_path = Path(row["path"])

        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Invalid manifest path: {row['path']}")

        path = dataset_root / relative_path

        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")

        if row["path"] in seen_paths:
            raise ValueError(f"Duplicate manifest path: {row['path']}")

        seen_paths.add(row["path"])

        if row["split"] not in split_paths:
            raise ValueError(f"Invalid split: {row['split']}")

        try:
            label = int(row["label"])
        except ValueError as exc:
            raise ValueError(f"Invalid label: {row['label']}") from exc

        if label not in (0, 1):
            raise ValueError(f"Unexpected label: {label}")

        expected_label = get_label_from_path(path)

        if label != expected_label:
            raise ValueError(
                f"Label mismatch for {path}: "
                f"manifest={label}, folder={expected_label}"
            )

        split_paths[row["split"]].append(path)

    if any(not paths for paths in split_paths.values()):
        raise ValueError("One or more dataset splits are empty.")

    return split_paths


def verify_class_distribution(
    train_paths,
    validation_paths,
    test_paths,
):
    """Verify that all splits contain both REAL and FAKE images."""

    distributions = {
        "train": class_distribution(train_paths),
        "validation": class_distribution(validation_paths),
        "test": class_distribution(test_paths),
    }

    for split, counts in distributions.items():
        print(f"{split.capitalize()}: {counts}")

        if counts["REAL"] == 0 or counts["FAKE"] == 0:
            raise ValueError(f"{split} split is missing a class.")

    return distributions


def build_cifake_dataloaders(
    batch_size: int = 64,
    seed: int = DEFAULT_SEED,
    dataset_root: Path = DATASET_ROOT,
    manifest_path: Path = MANIFEST_PATH,
    model_type: str = "cnn",
    num_workers: int = 2,
):
    """Create reproducible train, validation and test DataLoaders."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")

    split_paths = load_manifest(
        dataset_root=dataset_root,
        manifest_path=manifest_path,
    )

    train_paths = split_paths["train"]
    validation_paths = split_paths["validation"]
    test_paths = split_paths["test"]

    verify_class_distribution(
        train_paths,
        validation_paths,
        test_paths,
    )

    train_transform, evaluation_transform = build_transforms(model_type)

    train_dataset = CIFAKEDataset(
        train_paths,
        transform=train_transform,
    )

    validation_dataset = CIFAKEDataset(
        validation_paths,
        transform=evaluation_transform,
    )

    test_dataset = CIFAKEDataset(
        test_paths,
        transform=evaluation_transform,
    )

    generator = torch.Generator().manual_seed(seed)

    common_args = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **common_args,
    )

    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        **common_args,
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **common_args,
    )

    print("\nDataLoader preparation completed.")
    print(f"Model type: {model_type}")
    print(f"Image size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"Batch size: {batch_size}")

    return {
        "train_loader": train_loader,
        "validation_loader": validation_loader,
        "test_loader": test_loader,
        "train_dataset": train_dataset,
        "validation_dataset": validation_dataset,
        "test_dataset": test_dataset,
    }
