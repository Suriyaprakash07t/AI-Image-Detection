from __future__ import annotations

from pathlib import Path
from PIL import Image, UnidentifiedImageError


def collect_image_files(folder: Path) -> list[Path]:
    """Return supported image files in a folder."""
    if not folder.exists() or not folder.is_dir():
        return []

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
    return sorted(
        path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in image_extensions
    )


def inspect_folder(folder: Path) -> tuple[int, int, list[tuple[Path, str, int, int]]]:
    """Return (total_images, corrupted_count, valid_images_details)."""
    files = collect_image_files(folder)
    total_images = len(files)
    corrupted_count = 0
    valid_details: list[tuple[Path, str, int, int]] = []

    for file_path in files:
        try:
            with Image.open(file_path) as img:
                img.verify()

            with Image.open(file_path) as img:
                width, height = img.size

            valid_details.append((file_path, file_path.name, width, height))

        except (UnidentifiedImageError, OSError, ValueError):
            corrupted_count += 1

    return total_images, corrupted_count, valid_details


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    data_root = project_root / "data" / "raw" / "cifake"

    split_folders = [
        ("train/REAL", data_root / "train" / "REAL"),
        ("train/FAKE", data_root / "train" / "FAKE"),
        ("test/REAL", data_root / "test" / "REAL"),
        ("test/FAKE", data_root / "test" / "FAKE"),
    ]

    summary_lines: list[str] = []
    class_distribution = {"REAL": 0, "FAKE": 0}
    total_images = 0
    total_valid = 0
    total_corrupted = 0
    dimension_summary: dict[str, list[tuple[int, int]]] = {
        "REAL": [],
        "FAKE": [],
    }

    for label, folder in split_folders:
        folder_name = label
        folder_label = folder_name.split("/")[-1]

        if not folder.exists() or not folder.is_dir():
            summary_lines.append(f"{folder_name}: MISSING FOLDER")
            continue

        image_count, corrupted_count, valid_details = inspect_folder(folder)
        total_images += image_count
        total_corrupted += corrupted_count
        total_valid += len(valid_details)
        class_distribution[folder_label] += len(valid_details)

        for _, _, width, height in valid_details:
            dimension_summary[folder_label].append((width, height))

        print(f"\n{folder_name}")
        print(f"  Images found: {image_count}")
        print(f"  Valid images: {len(valid_details)}")
        print(f"  Corrupted images: {corrupted_count}")

        if valid_details:
            widths = [w for _, _, w, _ in valid_details]
            heights = [h for _, _, _, h in valid_details]
            min_w, max_w = min(widths), max(widths)
            min_h, max_h = min(heights), max(heights)
            avg_w = sum(widths) / len(widths)
            avg_h = sum(heights) / len(heights)

            print(f"  Dimensions: width {min_w}-{max_w} (avg {avg_w:.1f}), height {min_h}-{max_h} (avg {avg_h:.1f})")
        else:
            print("  Dimensions: no valid images found")

        summary_lines.append(
            f"{folder_name}: total={image_count}, valid={len(valid_details)}, corrupted={corrupted_count}"
        )

    print("\n=== DATASET SUMMARY ===")
    print(f"Total images found: {total_images}")
    print(f"Valid images: {total_valid}")
    print(f"Corrupted or unreadable images: {total_corrupted}")
    print("Class distribution:")
    print(f"  REAL: {class_distribution['REAL']}")
    print(f"  FAKE: {class_distribution['FAKE']}")

    if total_images > 0:
        print(f"Valid ratio: {total_valid / total_images:.2%}")
        print(f"Corruption ratio: {total_corrupted / total_images:.2%}")

    report_text = "\n".join(
        [
            "CIFAKE Dataset Inspection Report",
            "=" * 32,
            *summary_lines,
            "",
            "Overall Summary",
            "---------------",
            f"Total images found: {total_images}",
            f"Valid images: {total_valid}",
            f"Corrupted or unreadable images: {total_corrupted}",
            "Class distribution:",
            f"  REAL: {class_distribution['REAL']}",
            f"  FAKE: {class_distribution['FAKE']}",
            "",
            "Image validation status:",
            "- All valid images were opened successfully and their dimensions were read.",
            "- Corrupted images are listed as unreadable and not used in the valid count.",
        ]
    )

    report_path = project_root / "results" / "dataset_report.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text + "\n", encoding="utf-8")

    print(f"\nInspection report saved to: {report_path}")


if __name__ == "__main__":
    main()
