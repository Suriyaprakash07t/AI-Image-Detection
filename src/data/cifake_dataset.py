from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PIL import Image
from torch.utils.data import Dataset

REAL_LABEL = 0
FAKE_LABEL = 1
LABEL_NAMES = {REAL_LABEL: "REAL", FAKE_LABEL: "FAKE"}
VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"}


def find_image_files(directory: Path) -> list[Path]:
    """Return image files from a directory while ignoring missing folders."""
    if not directory.exists() or not directory.is_dir():
        return []

    return sorted(
        path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS
    )


def get_label_from_path(image_path: Path) -> int:
    """Map folder names to class IDs: REAL -> 0, FAKE -> 1."""
    class_name = image_path.parent.name.upper()

    if class_name == "REAL":
        return REAL_LABEL
    if class_name == "FAKE":
        return FAKE_LABEL

    raise ValueError(f"Unexpected folder name '{class_name}' for image: {image_path}")


class CIFAKEDataset(Dataset):
    """Dataset wrapper for the CIFAKE dataset that preserves folder-based labels."""

    def __init__(self, image_paths: Iterable[Path], transform=None, target_transform=None):
        self.image_paths = list(image_paths)
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        image_path = self.image_paths[index]
        image = Image.open(image_path).convert("RGB")
        label = get_label_from_path(image_path)

        if self.transform is not None:
            image = self.transform(image)

        if self.target_transform is not None:
            label = self.target_transform(label)

        return image, label


def class_distribution(image_paths: Iterable[Path]) -> dict[str, int]:
    """Return REAL/FAKE counts for a list of image paths."""
    counts = {"REAL": 0, "FAKE": 0}

    for image_path in image_paths:
        label_id = get_label_from_path(image_path)
        label_name = LABEL_NAMES[label_id]
        counts[label_name] += 1

    return counts
