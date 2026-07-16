#!/usr/bin/env python3
"""Controlled missing/noisy modality robustness evaluation.

This script uses existing Sen1Floods11 test tiles and the saved flood
segmentation checkpoint. It does not train or modify any model files.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch
import terratorch


PROJECT_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_DIR / "sen1floods11_v1.1"
DEFAULT_CHECKPOINT = PROJECT_DIR / "output" / "terramind_tiny_sen1floods11_improved" / "checkpoints" / "best-mIoU.ckpt"
DEFAULT_RESULTS_CSV = PROJECT_DIR / "results" / "missing_noisy_modality_robustness_results.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output" / "missing_noisy_modality_outputs"

S2_MEAN = np.array(
    [2357.089, 2137.385, 2018.788, 2082.986, 2295.651, 2854.537, 3122.849, 3040.560, 3306.481, 1473.847, 506.070, 2472.825, 1838.929],
    dtype=np.float32,
)
S2_STD = np.array(
    [1624.683, 1675.806, 1557.708, 1833.702, 1823.738, 1733.977, 1732.131, 1679.732, 1727.26, 1024.687, 442.165, 1331.411, 1160.419],
    dtype=np.float32,
)
S1_MEAN = np.array([-12.599, -20.293], dtype=np.float32)
S1_STD = np.array([5.195, 5.890], dtype=np.float32)

CONDITIONS = [
    "normal_s1_s2",
    "s2_degraded_cloudy",
    "s1_degraded_noisy",
    "s2_missing_ignored",
    "s1_missing_ignored",
]

CONDITION_LABELS = {
    "normal_s1_s2": "Normal S1+S2",
    "s2_degraded_cloudy": "S2 degraded/cloudy",
    "s1_degraded_noisy": "S1 degraded/noisy",
    "s2_missing_ignored": "S2 missing/ignored",
    "s1_missing_ignored": "S1 missing/ignored",
}


def read_tif(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read().astype(np.float32)


def load_sample(tile_id: str) -> tuple[np.ndarray, np.ndarray]:
    s2 = read_tif(DATASET_DIR / "data" / "S2L1CHand" / f"{tile_id}_S2Hand.tif")[:13]
    s1 = read_tif(DATASET_DIR / "data" / "S1GRDHand" / f"{tile_id}_S1Hand.tif")[:2]
    return s2, s1


def clamp01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def normalize_band(band: np.ndarray, lower: float = 2.0, upper: float = 98.0) -> np.ndarray:
    valid = np.isfinite(band)
    if not valid.any():
        return np.zeros_like(band, dtype=np.float32)
    lo, hi = np.percentile(band[valid], [lower, upper])
    if hi <= lo:
        hi = lo + 1e-6
    return np.clip((band - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def s2_to_rgb(s2: np.ndarray) -> np.ndarray:
    return np.dstack([normalize_band(s2[3]), normalize_band(s2[2]), normalize_band(s2[1])])


def sentinel2_reliability(s2: np.ndarray | None, available: bool) -> float:
    if not available or s2 is None:
        return 0.0
    rgb = s2_to_rgb(s2)
    brightness = float(rgb.mean())
    contrast = float(rgb.std())
    cloud_like_pct = float(np.all(rgb > 0.86, axis=-1).mean())
    contrast_score = clamp01(contrast / 0.22)
    cloud_penalty = clamp01(cloud_like_pct / 0.35)
    brightness_penalty = clamp01(abs(brightness - 0.45) / 0.45)
    return clamp01(0.55 * contrast_score + 0.45 * (1.0 - cloud_penalty) - 0.20 * brightness_penalty)


def sentinel1_reliability(s1: np.ndarray | None, available: bool) -> float:
    if not available or s1 is None:
        return 0.0
    valid = np.isfinite(s1)
    if not valid.any():
        return 0.0
    values = s1[valid]
    valid_pct = float(valid.mean())
    std_intensity = float(values.std())
    extreme_pct = float(((values < -45) | (values > 10)).mean())
    spread_quality = clamp01(1.0 - abs(std_intensity - 9.0) / 14.0)
    extreme_penalty = clamp01(extreme_pct / 0.12)
    return clamp01(0.45 * valid_pct + 0.35 * spread_quality + 0.20 * (1.0 - extreme_penalty))


def ndvi_reliability(s2: np.ndarray | None, available: bool) -> float:
    if not available or s2 is None:
        return float("nan")
    red = s2[3]
    nir = s2[7]
    ndvi = np.clip((nir - red) / (nir + red + 1e-6), -1.0, 1.0)
    valid = np.isfinite(ndvi) & (ndvi >= -1.0) & (ndvi <= 1.0)
    if not valid.any():
        return 0.0
    values = ndvi[valid]
    return clamp01(0.65 * float(valid.mean()) + 0.35 * clamp01(float(values.max() - values.min()) / 1.4))


def cloud_degrade_s2(s2: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    degraded = s2.copy()
    _, h, w = degraded.shape
    target_pixels = int(h * w * 0.45)
    covered = np.zeros((h, w), dtype=bool)
    attempts = 0
    while int(covered.sum()) < target_pixels and attempts < 240:
        attempts += 1
        patch_h = int(rng.integers(max(16, h // 9), max(17, h // 3)))
        patch_w = int(rng.integers(max(16, w // 9), max(17, w // 3)))
        y = int(rng.integers(0, max(1, h - patch_h)))
        x = int(rng.integers(0, max(1, w - patch_w)))
        covered[y : y + patch_h, x : x + patch_w] = True
    for band in range(degraded.shape[0]):
        degraded[band][covered] = max(float(np.nanpercentile(degraded[band], 99)), float(S2_MEAN[band] + 2.5 * S2_STD[band]))
    haze = rng.normal(0.0, 0.05, size=degraded.shape).astype(np.float32)
    return np.clip(degraded * (1.0 + haze), 0.0, None)


def noise_degrade_s1(s1: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = s1 + rng.normal(0.0, 9.0, size=s1.shape).astype(np.float32)
    artifact_mask = rng.random(size=noisy.shape) < 0.035
    artifact_values = rng.choice([-55.0, 12.0], size=noisy.shape).astype(np.float32)
    return np.where(artifact_mask, artifact_values, noisy)


def neutral_s2(shape: tuple[int, int, int]) -> np.ndarray:
    _, h, w = shape
    return np.broadcast_to(S2_MEAN[:, None, None], (len(S2_MEAN), h, w)).astype(np.float32).copy()


def neutral_s1(shape: tuple[int, int, int]) -> np.ndarray:
    _, h, w = shape
    return np.broadcast_to(S1_MEAN[:, None, None], (len(S1_MEAN), h, w)).astype(np.float32).copy()


def apply_condition(s2: np.ndarray, s1: np.ndarray, condition: str, seed: int) -> tuple[np.ndarray | None, np.ndarray | None, bool, bool]:
    if condition == "normal_s1_s2":
        return s2.copy(), s1.copy(), True, True
    if condition == "s2_degraded_cloudy":
        return cloud_degrade_s2(s2, seed), s1.copy(), True, True
    if condition == "s1_degraded_noisy":
        return s2.copy(), noise_degrade_s1(s1, seed), True, True
    if condition == "s2_missing_ignored":
        return None, s1.copy(), False, True
    if condition == "s1_missing_ignored":
        return s2.copy(), None, True, False
    raise ValueError(f"Unknown condition: {condition}")


def flood_prediction_reliability(
    model: Any,
    device: torch.device,
    s2: np.ndarray | None,
    s1: np.ndarray | None,
    original_s2_shape: tuple[int, int, int],
    original_s1_shape: tuple[int, int, int],
    s2_available: bool,
    s1_available: bool,
) -> tuple[float, float]:
    if not s1_available or not s2_available:
        return float("nan"), 0.0
    s2_input = np.nan_to_num((s2 if s2 is not None else neutral_s2(original_s2_shape))[:13], nan=0.0)
    s1_input = np.nan_to_num((s1 if s1 is not None else neutral_s1(original_s1_shape))[:2], nan=0.0)
    s2_norm = (s2_input - S2_MEAN[:, None, None]) / S2_STD[:, None, None]
    s1_norm = (s1_input - S1_MEAN[:, None, None]) / S1_STD[:, None, None]
    model_input = {
        "S2L1C": torch.from_numpy(s2_norm).unsqueeze(0).float().to(device),
        "S1GRD": torch.from_numpy(s1_norm).unsqueeze(0).float().to(device),
    }
    start = time.perf_counter()
    with torch.no_grad():
        output = model(model_input).output
        probabilities = torch.softmax(output, dim=1)[0].cpu().numpy()
    elapsed = time.perf_counter() - start
    pred_mask = probabilities.argmax(axis=0)
    confidence = float(probabilities.max(axis=0).mean())
    flood_confidence = float(probabilities[1][pred_mask == 1].mean()) if np.any(pred_mask == 1) else 0.0
    return clamp01(0.7 * confidence + 0.3 * flood_confidence), elapsed


def final_reliability_score(s1_score: float, s2_score: float, ndvi_score: float, flood_score: float) -> float:
    ndvi_value = 0.0 if math.isnan(ndvi_score) else ndvi_score
    flood_value = 0.0 if math.isnan(flood_score) else flood_score
    return clamp01(0.25 * s1_score + 0.25 * s2_score + 0.15 * ndvi_value + 0.35 * flood_value)


def most_trusted_component(s1_score: float, s2_score: float, ndvi_score: float, flood_score: float) -> str:
    items = [("Sentinel-1 radar", s1_score), ("Sentinel-2 optical", s2_score)]
    if not math.isnan(ndvi_score):
        items.append(("NDVI vegetation", ndvi_score))
    if not math.isnan(flood_score):
        items.append(("Flood prediction", flood_score))
    return max(items, key=lambda item: item[1])[0]


def trust_shift_correct(condition: str, s1_score: float, s2_score: float, trusted: str) -> str:
    if condition == "normal_s1_s2":
        return "balanced reference case"
    if condition == "s2_degraded_cloudy":
        return "yes" if s2_score < s1_score and trusted != "Sentinel-2 optical" else "no"
    if condition == "s1_degraded_noisy":
        return "yes" if s1_score < s2_score and trusted != "Sentinel-1 radar" else "no"
    if condition == "s2_missing_ignored":
        return "yes" if s2_score == 0.0 and trusted == "Sentinel-1 radar" else "no"
    if condition == "s1_missing_ignored":
        return "yes" if s1_score == 0.0 and trusted in {"Sentinel-2 optical", "NDVI vegetation"} else "no"
    return "unknown"


def interpretation(condition: str, shift: str) -> str:
    notes = {
        "normal_s1_s2": "Reference case with both S1 radar and S2 optical evidence available.",
        "s2_degraded_cloudy": "Cloud/brightness degradation lowers optical trust; adaptive ranking should prefer radar or flood evidence.",
        "s1_degraded_noisy": "Radar noise lowers S1 trust; adaptive ranking should prefer optical, NDVI, or flood evidence.",
        "s2_missing_ignored": "Optical evidence is absent, so S2 and NDVI trust are removed and radar should dominate.",
        "s1_missing_ignored": "Radar evidence is absent, so S1 trust is removed and optical/NDVI evidence should dominate.",
    }
    return f"{notes[condition]} Trust shift: {shift}."


def make_reliability_plot(summary: pd.DataFrame, output_dir: Path) -> Path:
    order = CONDITIONS
    plot_df = summary.set_index("condition").loc[order].reset_index()
    x = np.arange(len(plot_df))
    width = 0.18
    fig, ax = plt.subplots(figsize=(13, 6))
    series = [
        ("avg_s1_reliability", "S1 reliability"),
        ("avg_s2_reliability", "S2 reliability"),
        ("avg_flood_reliability", "Flood reliability"),
        ("avg_final_eo_reliability", "Final EO reliability"),
    ]
    for idx, (col, label) in enumerate(series):
        ax.bar(x + (idx - 1.5) * width, plot_df[col].fillna(0), width=width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_LABELS[c] for c in plot_df["condition"]], rotation=20, ha="right")
    ax.set_ylabel("Average reliability score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Controlled Missing/Noisy Modality Reliability Comparison", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=2)
    fig.tight_layout()
    path = output_dir / "robustness_reliability_comparison.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def make_trust_shift_plot(df: pd.DataFrame, summary: pd.DataFrame, output_dir: Path) -> Path:
    components = sorted(df["most trusted component"].unique())
    counts = df.groupby(["condition", "most trusted component"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=CONDITIONS, columns=components, fill_value=0)
    correctness = summary.set_index("condition").loc[CONDITIONS]["trust_shift_success_rate"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.5, 1.0]})
    bottom = np.zeros(len(counts))
    x = np.arange(len(counts))
    for component in components:
        values = counts[component].to_numpy()
        axes[0].bar(x, values, bottom=bottom, label=component)
        bottom += values
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([CONDITION_LABELS[c] for c in CONDITIONS], rotation=20, ha="right")
    axes[0].set_ylabel("Tile count")
    axes[0].set_title("Most Trusted Component by Condition", fontweight="bold")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.2)

    axes[1].bar(x, correctness.to_numpy(), color="#2f6f73")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([CONDITION_LABELS[c] for c in CONDITIONS], rotation=20, ha="right")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Trust shift success rate")
    axes[1].set_title("Adaptive Trust Shift Check", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    for idx, value in enumerate(correctness.to_numpy()):
        axes[1].text(idx, min(value + 0.03, 1.02), f"{value:.0%}", ha="center", fontsize=9)

    fig.tight_layout()
    path = output_dir / "trust_shift_summary.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for condition in CONDITIONS:
        cdf = df[df["condition"] == condition]
        trusted_counts = Counter(cdf["most trusted component"])
        shift_mask = cdf["trust shift correct"].isin(["yes", "balanced reference case"])
        rows.append(
            {
                "condition": condition,
                "n_tiles": int(cdf["tile_id"].nunique()),
                "avg_s1_reliability": float(cdf["S1 reliability"].mean()),
                "avg_s2_reliability": float(cdf["S2 reliability"].mean()),
                "avg_ndvi_reliability": float(cdf["NDVI reliability if available"].mean()),
                "avg_flood_reliability": float(cdf["flood reliability"].mean()),
                "avg_final_eo_reliability": float(cdf["final EO reliability"].mean()),
                "most_common_trusted_component": trusted_counts.most_common(1)[0][0],
                "trust_shift_success_rate": float(shift_mask.mean()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_size", type=int, default=25)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--results_csv", type=Path, default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    test_ids = [line.strip() for line in (DATASET_DIR / "splits" / "flood_test_data.txt").read_text().splitlines() if line.strip()]
    tile_ids = test_ids[: min(args.sample_size, len(test_ids))]
    if not tile_ids:
        raise ValueError("No test tiles selected.")

    device = torch.device("cpu")
    model = terratorch.tasks.SemanticSegmentationTask.load_from_checkpoint(args.checkpoint)
    model.eval()
    model.to(device)

    rows: list[dict[str, Any]] = []
    for tile_index, tile_id in enumerate(tile_ids):
        s2_original, s1_original = load_sample(tile_id)
        for condition in CONDITIONS:
            s2_conditioned, s1_conditioned, s2_available, s1_available = apply_condition(
                s2_original,
                s1_original,
                condition,
                args.seed + tile_index * 101,
            )
            s1_score = sentinel1_reliability(s1_conditioned, s1_available)
            s2_score = sentinel2_reliability(s2_conditioned, s2_available)
            ndvi_score = ndvi_reliability(s2_conditioned, s2_available)
            flood_score, inference_seconds = flood_prediction_reliability(
                model,
                device,
                s2_conditioned,
                s1_conditioned,
                s2_original.shape,
                s1_original.shape,
                s2_available,
                s1_available,
            )
            final_score = final_reliability_score(s1_score, s2_score, ndvi_score, flood_score)
            trusted = most_trusted_component(s1_score, s2_score, ndvi_score, flood_score)
            shift = trust_shift_correct(condition, s1_score, s2_score, trusted)
            rows.append(
                {
                    "tile_id": tile_id,
                    "condition": condition,
                    "S1 reliability": s1_score,
                    "S2 reliability": s2_score,
                    "NDVI reliability if available": ndvi_score,
                    "flood reliability": flood_score,
                    "land-cover reliability if applicable": float("nan"),
                    "final EO reliability": final_score,
                    "most trusted component": trusted,
                    "trust shift correct": shift,
                    "inference time seconds": inference_seconds,
                    "short interpretation": interpretation(condition, shift),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(args.results_csv, index=False)
    summary = summarize_results(df)
    summary_csv = args.output_dir / "missing_noisy_modality_robustness_condition_summary.csv"
    summary.to_csv(summary_csv, index=False)
    comparison_path = make_reliability_plot(summary, args.output_dir)
    trust_path = make_trust_shift_plot(df, summary, args.output_dir)

    metadata = {
        "sample_size": int(len(tile_ids)),
        "rows": int(len(df)),
        "conditions": CONDITIONS,
        "results_csv": str(args.results_csv.relative_to(PROJECT_DIR)),
        "condition_summary_csv": str(summary_csv.relative_to(PROJECT_DIR)),
        "robustness_reliability_comparison": str(comparison_path.relative_to(PROJECT_DIR)),
        "trust_shift_summary": str(trust_path.relative_to(PROJECT_DIR)),
        "average_results_per_condition": summary.to_dict(orient="records"),
    }
    metadata_path = args.output_dir / "missing_noisy_modality_robustness_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
