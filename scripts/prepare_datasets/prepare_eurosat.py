#!/usr/bin/env python3
"""Download and prepare EuroSAT for student-level land-cover classification.

This script is intentionally simple:
- downloads EuroSAT RGB using torchvision
- creates deterministic train/val/test CSV splits
- saves a class mapping JSON
- prints a dataset summary

No model training happens in this phase.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from torchvision.datasets import EuroSAT


DEFAULT_ROOT = Path("datasets/landcover/eurosat")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare EuroSAT dataset splits.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="EuroSAT output root folder.")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Train split ratio per class.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio per class.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic splits.")
    return parser.parse_args()


def get_samples(dataset: EuroSAT) -> list[tuple[Path, int]]:
    """Return sample paths and labels from torchvision EuroSAT."""
    if hasattr(dataset, "samples"):
        return [(Path(path), int(label)) for path, label in dataset.samples]

    if hasattr(dataset, "_image_files") and hasattr(dataset, "_labels"):
        return [(Path(path), int(label)) for path, label in zip(dataset._image_files, dataset._labels)]

    raise RuntimeError("Could not find sample paths on the torchvision EuroSAT object.")


def write_split_csv(path: Path, rows: list[tuple[Path, int]], classes: list[str]) -> None:
    """Write split CSV with path, numeric label, and class name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "class_name"])
        writer.writeheader()
        for image_path, label in rows:
            writer.writerow(
                {
                    "path": str(image_path),
                    "label": label,
                    "class_name": classes[label],
                }
            )


def main() -> None:
    args = parse_args()
    args.root.mkdir(parents=True, exist_ok=True)

    print("EuroSAT root:", args.root.resolve())
    print("Downloading/loading EuroSAT RGB with torchvision...")
    dataset = EuroSAT(root=str(args.root), download=True)

    classes = list(dataset.classes)
    samples = get_samples(dataset)
    counts = Counter(label for _, label in samples)

    if not samples:
        raise RuntimeError("EuroSAT loaded, but no samples were found.")

    with Image.open(samples[0][0]) as img:
        image_size = img.size
        image_mode = img.mode

    by_class: dict[int, list[tuple[Path, int]]] = defaultdict(list)
    for image_path, label in samples:
        by_class[label].append((image_path, label))

    train_rows: list[tuple[Path, int]] = []
    val_rows: list[tuple[Path, int]] = []
    test_rows: list[tuple[Path, int]] = []
    rng = random.Random(args.seed)

    for label, rows in sorted(by_class.items()):
        rows = rows[:]
        rng.shuffle(rows)
        n = len(rows)
        n_train = int(n * args.train_ratio)
        n_val = int(n * args.val_ratio)

        train_rows.extend(rows[:n_train])
        val_rows.extend(rows[n_train : n_train + n_val])
        test_rows.extend(rows[n_train + n_val :])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(test_rows)

    split_dir = args.root / "splits"
    write_split_csv(split_dir / "train.csv", train_rows, classes)
    write_split_csv(split_dir / "val.csv", val_rows, classes)
    write_split_csv(split_dir / "test.csv", test_rows, classes)

    class_mapping = {class_name: idx for idx, class_name in enumerate(classes)}
    (args.root / "class_mapping.json").write_text(json.dumps(class_mapping, indent=2))

    summary = {
        "dataset_name": "EuroSAT RGB",
        "task": "land-cover image classification",
        "root": str(args.root.resolve()),
        "num_classes": len(classes),
        "class_names": classes,
        "total_images": len(samples),
        "image_size": list(image_size),
        "image_mode": image_mode,
        "input_type": "RGB JPEG images from Sentinel-2 patches",
        "images_per_class": {classes[label]: counts[label] for label in range(len(classes))},
        "split_counts": {
            "train": len(train_rows),
            "val": len(val_rows),
            "test": len(test_rows),
        },
        "split_ratio": {
            "train": args.train_ratio,
            "val": args.val_ratio,
            "test": round(1.0 - args.train_ratio - args.val_ratio, 4),
        },
        "notes": "Phase 4 only prepares the dataset. No model training is performed.",
    }

    (args.root / "dataset_summary.json").write_text(json.dumps(summary, indent=2))

    print("\nEuroSAT preparation complete.")
    print("Number of classes:", summary["num_classes"])
    print("Class names:", ", ".join(classes))
    print("Total images:", summary["total_images"])
    print("Image size:", image_size)
    print("Image mode:", image_mode)
    print("Split counts:", summary["split_counts"])
    print("\nImages per class:")
    for class_name, count in summary["images_per_class"].items():
        print(f"- {class_name}: {count}")
    print("\nSaved:")
    print("-", args.root / "class_mapping.json")
    print("-", args.root / "dataset_summary.json")
    print("-", split_dir / "train.csv")
    print("-", split_dir / "val.csv")
    print("-", split_dir / "test.csv")


if __name__ == "__main__":
    main()
