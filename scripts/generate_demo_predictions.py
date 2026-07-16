import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import terratorch
import torch


DATASET_PATH = Path("sen1floods11_v1.1")
DEFAULT_CHECKPOINT_PATH = Path("output/terramind_tiny_sen1floods11_demo/checkpoints/best-mIoU.ckpt")
DEFAULT_OUTPUT_DIR = Path("output/terramind_tiny_sen1floods11_demo/predictions")


def build_datamodule() -> terratorch.datamodules.GenericMultiModalDataModule:
    return terratorch.datamodules.GenericMultiModalDataModule(
        task="segmentation",
        batch_size=4,
        num_workers=0,
        num_classes=2,
        modalities=["S2L1C", "S1GRD"],
        rgb_indices={
            "S2L1C": [3, 2, 1],
            "S1GRD": [0, 1, 0],
        },
        train_data_root={
            "S2L1C": DATASET_PATH / "data/S2L1CHand",
            "S1GRD": DATASET_PATH / "data/S1GRDHand",
        },
        train_label_data_root=DATASET_PATH / "data/LabelHand",
        val_data_root={
            "S2L1C": DATASET_PATH / "data/S2L1CHand",
            "S1GRD": DATASET_PATH / "data/S1GRDHand",
        },
        val_label_data_root=DATASET_PATH / "data/LabelHand",
        test_data_root={
            "S2L1C": DATASET_PATH / "data/S2L1CHand",
            "S1GRD": DATASET_PATH / "data/S1GRDHand",
        },
        test_label_data_root=DATASET_PATH / "data/LabelHand",
        train_split=DATASET_PATH / "splits/flood_train_data.txt",
        val_split=DATASET_PATH / "splits/flood_valid_data.txt",
        test_split=DATASET_PATH / "splits/flood_test_data.txt",
        image_grep={
            "S2L1C": "*_S2Hand.tif",
            "S1GRD": "*_S1Hand.tif",
        },
        label_grep="*_LabelHand.tif",
        no_label_replace=-1,
        no_data_replace=0,
        means={
            "S2L1C": [2357.089, 2137.385, 2018.788, 2082.986, 2295.651, 2854.537, 3122.849, 3040.560, 3306.481, 1473.847, 506.070, 2472.825, 1838.929],
            "S1GRD": [-12.599, -20.293],
        },
        stds={
            "S2L1C": [1624.683, 1675.806, 1557.708, 1833.702, 1823.738, 1733.977, 1732.131, 1679.732, 1727.26, 1024.687, 442.165, 1331.411, 1160.419],
            "S1GRD": [5.195, 5.890],
        },
        check_stackability=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    datamodule = build_datamodule()
    datamodule.setup("test")
    test_dataset = datamodule.test_dataset
    test_loader = datamodule.test_dataloader()

    model = terratorch.tasks.SemanticSegmentationTask.load_from_checkpoint(args.checkpoint)
    model.eval()

    with torch.no_grad():
        batch = next(iter(test_loader))
        original_images = batch["image"].copy()
        batch = datamodule.aug(batch)
        model_input = {
            modality: value.to(model.device)
            for modality, value in batch["image"].items()
        }
        outputs = model(model_input)
        predictions = torch.argmax(outputs.output, dim=1).cpu().numpy()

    for index in range(min(4, len(predictions))):
        sample = {
            "S2L1C": original_images["S2L1C"][index].cpu(),
            "S1GRD": original_images["S1GRD"][index].cpu(),
            "mask": batch["mask"][index].cpu(),
            "prediction": predictions[index],
        }
        test_dataset.plot(sample)
        figure_path = args.output_dir / f"prediction_sample_{index + 1}.png"
        plt.savefig(figure_path, dpi=180, bbox_inches="tight")
        plt.close("all")
        print(figure_path)


if __name__ == "__main__":
    main()
