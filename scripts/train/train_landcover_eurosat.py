#!/usr/bin/env python3
"""Train a small EuroSAT land-cover classifier.

This is Phase 5 of the student-level TerraMind-inspired multimodal EO system.
It is a separate land-cover classification task and does not modify the flood,
NDVI, or water-body notebooks.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_DIR = PROJECT_DIR / "datasets" / "landcover" / "eurosat"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output" / "landcover_eurosat"


@dataclass
class EpochMetrics:
    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float


class EuroSATCsvDataset(Dataset):
    """Simple Dataset that reads image paths and labels from a split CSV."""

    def __init__(self, csv_path: Path, transform=None) -> None:
        self.csv_path = Path(csv_path)
        self.transform = transform
        self.rows = []

        with self.csv_path.open(newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                image_path = Path(row["path"])
                if not image_path.is_absolute():
                    image_path = PROJECT_DIR / image_path
                self.rows.append(
                    {
                        "path": image_path,
                        "label": int(row["label"]),
                        "class_name": row["class_name"],
                    }
                )

        if not self.rows:
            raise RuntimeError(f"No rows found in {self.csv_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image = Image.open(row["path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, row["label"]


class SmallEuroSATCNN(nn.Module):
    """A compact CNN that trains quickly on 64x64 EuroSAT RGB images."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a small EuroSAT land-cover classifier.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def make_loaders(dataset_dir: Path, batch_size: int, num_workers: int):
    transform_train = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.3444, 0.3803, 0.4078], std=[0.2037, 0.1366, 0.1148]),
        ]
    )
    transform_eval = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.3444, 0.3803, 0.4078], std=[0.2037, 0.1366, 0.1148]),
        ]
    )

    train_ds = EuroSATCsvDataset(dataset_dir / "splits" / "train.csv", transform_train)
    val_ds = EuroSATCsvDataset(dataset_dir / "splits" / "val.csv", transform_eval)
    test_ds = EuroSATCsvDataset(dataset_dir / "splits" / "test.csv", transform_eval)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader


def run_epoch(model, loader, criterion, optimizer, device: torch.device | None = None):
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = criterion(logits, labels)
            if is_train:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

    return total_loss / total, correct / total


def evaluate_with_predictions(model, loader, criterion, device: torch.device, num_classes: int):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            preds = logits.argmax(dim=1)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            correct += (preds == labels).sum().item()
            total += batch_size
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for label, pred in zip(all_labels, all_preds):
        cm[label, pred] += 1

    return total_loss / total, correct / total, cm


def save_training_curves(metrics: list[EpochMetrics], output_dir: Path) -> None:
    epochs = [m.epoch for m in metrics]
    train_loss = [m.train_loss for m in metrics]
    val_loss = [m.val_loss for m in metrics]
    train_acc = [m.train_accuracy for m in metrics]
    val_acc = [m.val_accuracy for m in metrics]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, train_loss, marker="o", label="Train loss")
    axes[0].plot(epochs, val_loss, marker="o", label="Val loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, train_acc, marker="o", label="Train accuracy")
    axes[1].plot(epochs, val_acc, marker="o", label="Val accuracy")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(cm: np.ndarray, class_names: list[str], output_dir: Path) -> None:
    np.savetxt(output_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title("EuroSAT Test Confusion Matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    class_mapping_path = args.dataset_dir / "class_mapping.json"
    summary_path = args.dataset_dir / "dataset_summary.json"
    if not class_mapping_path.exists() or not summary_path.exists():
        raise FileNotFoundError("Run scripts/prepare_datasets/prepare_eurosat.py before training.")

    class_mapping = json.loads(class_mapping_path.read_text())
    summary = json.loads(summary_path.read_text())
    class_names = summary["class_names"]
    num_classes = len(class_names)

    shutil.copy2(class_mapping_path, args.output_dir / "class_mapping.json")
    shutil.copy2(summary_path, args.output_dir / "dataset_summary.json")

    device = get_device()
    print("Dataset:", args.dataset_dir)
    print("Output:", args.output_dir)
    print("Classes:", class_names)
    print("Device:", device)

    train_loader, val_loader, test_loader = make_loaders(args.dataset_dir, args.batch_size, args.num_workers)
    model = SmallEuroSATCNN(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    metrics: list[EpochMetrics] = []
    best_val_acc = -1.0
    best_checkpoint_path = args.output_dir / "best_landcover_eurosat_cnn.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, None, device)
        epoch_metrics = EpochMetrics(epoch, train_loss, train_acc, val_loss, val_acc)
        metrics.append(epoch_metrics)

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "class_mapping": class_mapping,
                    "epoch": epoch,
                    "val_accuracy": val_acc,
                    "model_name": "SmallEuroSATCNN",
                },
                best_checkpoint_path,
            )

    checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc, cm = evaluate_with_predictions(model, test_loader, criterion, device, num_classes)

    with (args.output_dir / "training_log.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(metrics[0]).keys()))
        writer.writeheader()
        for row in metrics:
            writer.writerow(asdict(row))

    results = {
        "model_name": "SmallEuroSATCNN",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "device": str(device),
        "best_validation_accuracy": best_val_acc,
        "best_checkpoint": str(best_checkpoint_path),
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "class_names": class_names,
        "notes": "Student-level EuroSAT land-cover classification model. Not a full TerraMind reproduction.",
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    save_training_curves(metrics, args.output_dir)
    save_confusion_matrix(cm, class_names, args.output_dir)

    print("\nTraining complete.")
    print("Best validation accuracy:", f"{best_val_acc:.4f}")
    print("Final test accuracy:", f"{test_acc:.4f}")
    print("Saved checkpoint:", best_checkpoint_path)
    print("Saved metrics:", args.output_dir / "metrics.json")
    print("Saved training log:", args.output_dir / "training_log.csv")
    print("Saved confusion matrix:", args.output_dir / "confusion_matrix.png")


if __name__ == "__main__":
    main()
