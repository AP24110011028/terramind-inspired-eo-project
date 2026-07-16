#!/usr/bin/env python3
"""Train an improved EuroSAT land-cover classifier with ResNet18 or MobileNetV2.

This script is intentionally separate from the existing small-CNN baseline.
It writes all outputs to a new folder so the previous checkpoint and notebooks
remain untouched.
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
from torchvision import models, transforms


PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_DIR = PROJECT_DIR / "datasets" / "landcover" / "eurosat"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output" / "landcover_eurosat_resnet18"
BASELINE_METRICS_PATH = PROJECT_DIR / "output" / "landcover_eurosat" / "metrics.json"


@dataclass
class EpochMetrics:
    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float
    learning_rate: float


class EuroSATCsvDataset(Dataset):
    """Dataset backed by the prepared EuroSAT split CSV files."""

    def __init__(self, csv_path: Path, transform=None) -> None:
        self.csv_path = Path(csv_path)
        self.transform = transform
        self.rows: list[dict[str, object]] = []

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
        return image, int(row["label"]), str(row["path"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ResNet18/MobileNetV2 on EuroSAT RGB.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", choices=["resnet18", "mobilenet_v2"], default="resnet18")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--early-stopping-patience", type=int, default=4)
    parser.add_argument(
        "--pretrained",
        choices=["auto", "yes", "no"],
        default="auto",
        help="Use pretrained ImageNet weights when available. auto falls back to scratch.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def write_training_log(metrics: list[EpochMetrics], output_dir: Path) -> None:
    if not metrics:
        return
    with (output_dir / "training_log.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(metrics[0]).keys()))
        writer.writeheader()
        for row in metrics:
            writer.writerow(asdict(row))


def get_transforms(image_size: int):
    """Use ImageNet normalization because ResNet/MobileNet weights are ImageNet-based."""
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )
    return train_transform, eval_transform


def make_loaders(dataset_dir: Path, batch_size: int, image_size: int, num_workers: int):
    train_transform, eval_transform = get_transforms(image_size)

    train_ds = EuroSATCsvDataset(dataset_dir / "splits" / "train.csv", train_transform)
    val_ds = EuroSATCsvDataset(dataset_dir / "splits" / "val.csv", eval_transform)
    test_ds = EuroSATCsvDataset(dataset_dir / "splits" / "test.csv", eval_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader


def try_get_weights(model_name: str, pretrained_arg: str):
    if pretrained_arg == "no":
        return None, "scratch"

    try:
        if model_name == "resnet18":
            return models.ResNet18_Weights.DEFAULT, "imagenet"
        if model_name == "mobilenet_v2":
            return models.MobileNet_V2_Weights.DEFAULT, "imagenet"
    except Exception as exc:
        if pretrained_arg == "yes":
            raise RuntimeError(f"Could not load pretrained weights for {model_name}") from exc
        print(f"Pretrained weights unavailable for {model_name}; training from scratch. Reason: {exc}")

    return None, "scratch"


def build_model(model_name: str, num_classes: int, pretrained_arg: str):
    """Build model and replace the classification head for EuroSAT classes."""
    weights, weight_source = try_get_weights(model_name, pretrained_arg)

    try:
        if model_name == "resnet18":
            model = models.resnet18(weights=weights)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
            return model, "resnet18", weight_source

        model = models.mobilenet_v2(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model, "mobilenet_v2", weight_source
    except Exception as exc:
        if model_name == "resnet18":
            print(f"ResNet18 failed to build; falling back to MobileNetV2. Reason: {exc}")
            fallback_weights, fallback_source = try_get_weights("mobilenet_v2", "auto")
            model = models.mobilenet_v2(weights=fallback_weights)
            model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
            return model, "mobilenet_v2", fallback_source
        raise


def run_epoch(model, loader, criterion, optimizer, device: torch.device):
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels, _paths in loader:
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
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_size

    return total_loss / total, correct / total


def evaluate_with_predictions(model, loader, criterion, device: torch.device, num_classes: int):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds: list[int] = []
    all_labels: list[int] = []
    all_confidences: list[float] = []
    all_paths: list[str] = []

    with torch.no_grad():
        for images, labels, paths in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            probs = torch.softmax(logits, dim=1)
            confidences, preds = probs.max(dim=1)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            correct += (preds == labels).sum().item()
            total += batch_size
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            all_confidences.extend(confidences.cpu().numpy().tolist())
            all_paths.extend(list(paths))

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for label, pred in zip(all_labels, all_preds):
        cm[label, pred] += 1

    return total_loss / total, correct / total, cm, all_labels, all_preds, all_confidences, all_paths


def save_training_curves(metrics: list[EpochMetrics], output_dir: Path) -> None:
    epochs = [m.epoch for m in metrics]
    train_loss = [m.train_loss for m in metrics]
    val_loss = [m.val_loss for m in metrics]
    train_acc = [m.train_accuracy for m in metrics]
    val_acc = [m.val_accuracy for m in metrics]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, train_loss, marker="o", label="Train loss")
    axes[0].plot(epochs, val_loss, marker="o", label="Validation loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, train_acc, marker="o", label="Train accuracy")
    axes[1].plot(epochs, val_acc, marker="o", label="Validation accuracy")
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


def save_prediction_examples(
    paths: list[str],
    labels: list[int],
    preds: list[int],
    confidences: list[float],
    class_names: list[str],
    output_dir: Path,
    max_examples: int = 16,
) -> None:
    """Save a compact grid of test predictions."""
    rng = random.Random(42)
    indices = list(range(len(paths)))
    rng.shuffle(indices)
    selected = indices[:max_examples]

    cols = 4
    rows = int(np.ceil(len(selected) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13, 3.3 * rows))
    axes = np.array(axes).reshape(-1)

    for ax, idx in zip(axes, selected):
        image = Image.open(paths[idx]).convert("RGB")
        true_name = class_names[labels[idx]]
        pred_name = class_names[preds[idx]]
        confidence = confidences[idx] * 100
        color = "green" if labels[idx] == preds[idx] else "red"

        ax.imshow(image)
        ax.set_title(
            f"True: {true_name}\nPred: {pred_name} ({confidence:.1f}%)",
            color=color,
            fontsize=9,
        )
        ax.axis("off")

    for ax in axes[len(selected) :]:
        ax.axis("off")

    fig.suptitle("EuroSAT Improved Model Prediction Examples", fontsize=16, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_dir / "prediction_examples.png", dpi=180, bbox_inches="tight")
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

    baseline_test_accuracy = None
    if BASELINE_METRICS_PATH.exists():
        baseline_metrics = json.loads(BASELINE_METRICS_PATH.read_text())
        baseline_test_accuracy = baseline_metrics.get("test_accuracy")

    device = get_device()
    print("Dataset:", args.dataset_dir)
    print("Output:", args.output_dir)
    print("Requested model:", args.model)
    print("Classes:", class_names)
    print("Device:", device)
    print("Baseline CNN test accuracy:", baseline_test_accuracy)

    train_loader, val_loader, test_loader = make_loaders(
        args.dataset_dir, args.batch_size, args.image_size, args.num_workers
    )

    model, model_used, weight_source = build_model(args.model, num_classes, args.pretrained)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    metrics: list[EpochMetrics] = []
    best_val_acc = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    checkpoint_name = f"best_landcover_eurosat_{model_used}.pt"
    best_checkpoint_path = args.output_dir / checkpoint_name

    print("Model used:", model_used)
    print("Weight source:", weight_source)
    print("Best checkpoint will be saved to:", best_checkpoint_path)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, None, device)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_acc)

        epoch_metrics = EpochMetrics(epoch, train_loss, train_acc, val_loss, val_acc, current_lr)
        metrics.append(epoch_metrics)
        write_training_log(metrics, args.output_dir)

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f} | lr {current_lr:.2e}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "class_mapping": class_mapping,
                    "epoch": epoch,
                    "val_accuracy": val_acc,
                    "model_name": model_used,
                    "weight_source": weight_source,
                    "image_size": args.image_size,
                },
                best_checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.early_stopping_patience:
            print(f"Early stopping triggered after {epoch} epochs.")
            break

    checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc, cm, labels, preds, confidences, paths = evaluate_with_predictions(
        model, test_loader, criterion, device, num_classes
    )

    save_training_curves(metrics, args.output_dir)
    save_confusion_matrix(cm, class_names, args.output_dir)
    save_prediction_examples(paths, labels, preds, confidences, class_names, args.output_dir)

    improvement_over_baseline = None
    if baseline_test_accuracy is not None:
        improvement_over_baseline = test_acc - float(baseline_test_accuracy)

    results = {
        "model_name": model_used,
        "weight_source": weight_source,
        "epochs_requested": args.epochs,
        "epochs_completed": len(metrics),
        "best_epoch": best_epoch,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "image_size": args.image_size,
        "device": str(device),
        "best_validation_accuracy": best_val_acc,
        "best_checkpoint": str(best_checkpoint_path),
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "baseline_cnn_test_accuracy": baseline_test_accuracy,
        "test_accuracy_improvement_over_cnn": improvement_over_baseline,
        "class_names": class_names,
        "notes": "Improved EuroSAT land-cover classifier for the TerraMind-inspired practical research implementation.",
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(results, indent=2))

    print("\nTraining complete.")
    print("Model used:", model_used)
    print("Weight source:", weight_source)
    print("Best validation accuracy:", f"{best_val_acc:.4f}")
    print("Final test accuracy:", f"{test_acc:.4f}")
    if improvement_over_baseline is not None:
        print("Improvement over baseline CNN:", f"{improvement_over_baseline:+.4f}")
    print("Saved checkpoint:", best_checkpoint_path)
    print("Saved metrics:", args.output_dir / "metrics.json")
    print("Saved training log:", args.output_dir / "training_log.csv")
    print("Saved confusion matrix:", args.output_dir / "confusion_matrix.png")
    print("Saved prediction examples:", args.output_dir / "prediction_examples.png")


if __name__ == "__main__":
    main()
