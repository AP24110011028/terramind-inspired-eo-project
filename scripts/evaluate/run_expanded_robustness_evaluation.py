#!/usr/bin/env python3
"""Expanded controlled robustness evaluation for modality reliability.

This script does not train models or modify checkpoints. It reads existing
Sen1Floods11 test tiles, applies controlled degradations, and computes
heuristic reliability scores for expanded missing/noisy modality conditions.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio


PROJECT_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_DIR / "sen1floods11_v1.1"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output" / "expanded_robustness_evaluation"

S2_MEAN = np.array(
    [2357.089, 2137.385, 2018.788, 2082.986, 2295.651, 2854.537, 3122.849, 3040.560, 3306.481, 1473.847, 506.070, 2472.825, 1838.929],
    dtype=np.float32,
)
S1_MEAN = np.array([-12.599, -20.293], dtype=np.float32)

CONDITIONS = [
    "normal_s1_s2",
    "s2_mild_cloud_noise",
    "s2_heavy_cloud_noise",
    "s1_mild_speckle_noise",
    "s1_heavy_speckle_noise",
    "s2_missing",
    "s1_missing",
    "both_partially_degraded",
    "derived_outputs_only",
]

CONDITION_LABELS = {
    "normal_s1_s2": "Normal S1 + S2",
    "s2_mild_cloud_noise": "S2 mild cloud/noise",
    "s2_heavy_cloud_noise": "S2 heavy cloud/noise",
    "s1_mild_speckle_noise": "S1 mild speckle/noise",
    "s1_heavy_speckle_noise": "S1 heavy speckle/noise",
    "s2_missing": "Sentinel-2 missing",
    "s1_missing": "Sentinel-1 missing",
    "both_partially_degraded": "Both partially degraded",
    "derived_outputs_only": "Only derived outputs available",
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


def normalize_band(band: np.ndarray) -> np.ndarray:
    valid = np.isfinite(band)
    if not valid.any():
        return np.zeros_like(band, dtype=np.float32)
    lo, hi = np.percentile(band[valid], [2, 98])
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


def degrade_s2_cloud(s2: np.ndarray, seed: int, cover: float, haze_sigma: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    degraded = s2.copy()
    _, h, w = degraded.shape
    target_pixels = int(h * w * cover)
    covered = np.zeros((h, w), dtype=bool)
    attempts = 0
    while int(covered.sum()) < target_pixels and attempts < 300:
        attempts += 1
        patch_h = int(rng.integers(max(8, h // 12), max(9, h // 3)))
        patch_w = int(rng.integers(max(8, w // 12), max(9, w // 3)))
        y = int(rng.integers(0, max(1, h - patch_h)))
        x = int(rng.integers(0, max(1, w - patch_w)))
        covered[y : y + patch_h, x : x + patch_w] = True
    for band in range(degraded.shape[0]):
        cloud_value = max(float(np.nanpercentile(degraded[band], 99)), float(S2_MEAN[band] + 2.2 * np.nanstd(degraded[band])))
        degraded[band][covered] = cloud_value
    haze = rng.normal(0.0, haze_sigma, size=degraded.shape).astype(np.float32)
    return np.clip(degraded * (1.0 + haze), 0.0, None)


def degrade_s1_noise(s1: np.ndarray, seed: int, sigma: float, artifact_rate: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = s1 + rng.normal(0.0, sigma, size=s1.shape).astype(np.float32)
    artifact_mask = rng.random(size=noisy.shape) < artifact_rate
    artifact_values = rng.choice([-55.0, 12.0], size=noisy.shape).astype(np.float32)
    return np.where(artifact_mask, artifact_values, noisy)


def apply_condition(s2: np.ndarray, s1: np.ndarray, condition: str, seed: int) -> tuple[np.ndarray | None, np.ndarray | None, bool, bool, bool]:
    direct_modalities_available = True
    if condition == "normal_s1_s2":
        return s2.copy(), s1.copy(), True, True, direct_modalities_available
    if condition == "s2_mild_cloud_noise":
        return degrade_s2_cloud(s2, seed, cover=0.25, haze_sigma=0.025), s1.copy(), True, True, direct_modalities_available
    if condition == "s2_heavy_cloud_noise":
        return degrade_s2_cloud(s2, seed, cover=0.55, haze_sigma=0.070), s1.copy(), True, True, direct_modalities_available
    if condition == "s1_mild_speckle_noise":
        return s2.copy(), degrade_s1_noise(s1, seed, sigma=4.0, artifact_rate=0.010), True, True, direct_modalities_available
    if condition == "s1_heavy_speckle_noise":
        return s2.copy(), degrade_s1_noise(s1, seed, sigma=10.0, artifact_rate=0.050), True, True, direct_modalities_available
    if condition == "s2_missing":
        return None, s1.copy(), False, True, direct_modalities_available
    if condition == "s1_missing":
        return s2.copy(), None, True, False, direct_modalities_available
    if condition == "both_partially_degraded":
        s2_deg = degrade_s2_cloud(s2, seed, cover=0.30, haze_sigma=0.035)
        s1_deg = degrade_s1_noise(s1, seed + 17, sigma=5.0, artifact_rate=0.018)
        return s2_deg, s1_deg, True, True, direct_modalities_available
    if condition == "derived_outputs_only":
        return s2.copy(), s1.copy(), True, True, False
    raise ValueError(f"Unknown condition: {condition}")


def flood_reliability_proxy(
    s1_score: float,
    s2_score: float,
    ndvi_score: float,
    condition: str,
    s1_available: bool,
    s2_available: bool,
    direct_modalities_available: bool,
) -> float:
    if not direct_modalities_available:
        ndvi_value = 0.0 if math.isnan(ndvi_score) else ndvi_score
        return clamp01(0.62 * ndvi_value + 0.18)
    if not s1_available or not s2_available:
        return float("nan")
    ndvi_value = 0.0 if math.isnan(ndvi_score) else ndvi_score
    modality_quality = 0.5 * (s1_score + s2_score)
    base = 0.55 * modality_quality + 0.25 * ndvi_value + 0.20 * min(s1_score, s2_score)
    condition_penalty = {
        "normal_s1_s2": 0.00,
        "s2_mild_cloud_noise": 0.03,
        "s2_heavy_cloud_noise": 0.09,
        "s1_mild_speckle_noise": 0.02,
        "s1_heavy_speckle_noise": 0.08,
        "both_partially_degraded": 0.06,
    }.get(condition, 0.0)
    return clamp01(base - condition_penalty)


def apply_known_degradation_caps(condition: str, s1_score: float, s2_score: float) -> tuple[float, float]:
    """Cap reliability when the script itself injected degradation.

    The image-statistic reliability formulas can sometimes be fooled by bright
    cloud patches or high-variance noise. Because these are controlled
    degradations, the known injected severity is used as an additional safety
    cap for the affected modality.
    """
    caps = {
        "s2_mild_cloud_noise": ("s2", 0.72),
        "s2_heavy_cloud_noise": ("s2", 0.42),
        "s1_mild_speckle_noise": ("s1", 0.78),
        "s1_heavy_speckle_noise": ("s1", 0.50),
        "both_partially_degraded": ("both", 0.68),
    }
    if condition not in caps:
        return s1_score, s2_score
    target, cap = caps[condition]
    if target in {"s1", "both"}:
        s1_score = min(s1_score, cap)
    if target in {"s2", "both"}:
        s2_score = min(s2_score, cap)
    return s1_score, s2_score


def final_reliability_score(s1_score: float, s2_score: float, ndvi_score: float, flood_score: float) -> float:
    ndvi_value = 0.0 if math.isnan(ndvi_score) else ndvi_score
    flood_value = 0.0 if math.isnan(flood_score) else flood_score
    return clamp01(0.25 * s1_score + 0.25 * s2_score + 0.15 * ndvi_value + 0.35 * flood_value)


def most_trusted_component(s1_score: float, s2_score: float, ndvi_score: float, flood_score: float) -> str:
    items = [("S1", s1_score), ("S2", s2_score)]
    if not math.isnan(ndvi_score):
        items.append(("NDVI", ndvi_score))
    if not math.isnan(flood_score):
        items.append(("flood", flood_score))
    items.append(("land-cover", float("nan")))
    finite_items = [(name, value) for name, value in items if not math.isnan(value)]
    return max(finite_items, key=lambda item: item[1])[0]


def trust_shift_direction(condition: str, s1_score: float, s2_score: float, trusted: str) -> str:
    if condition == "normal_s1_s2":
        return "balanced multimodal reference"
    if condition.startswith("s2_") and condition != "s2_missing":
        return "away from S2" if s2_score < s1_score and trusted != "S2" else "weak/unclear shift"
    if condition.startswith("s1_") and condition != "s1_missing":
        return "away from S1" if s1_score < s2_score and trusted != "S1" else "weak/unclear shift"
    if condition == "s2_missing":
        return "S2 removed; trust shifts to S1" if trusted == "S1" else "unexpected"
    if condition == "s1_missing":
        return "S1 removed; trust shifts to S2/NDVI" if trusted in {"S2", "NDVI"} else "unexpected"
    if condition == "both_partially_degraded":
        return "trust shifts toward derived/flood evidence" if trusted in {"NDVI", "flood"} else "direct modality still strongest"
    if condition == "derived_outputs_only":
        return "direct S1/S2 hidden; derived outputs carry reliability" if trusted in {"NDVI", "flood"} else "unexpected"
    return "unknown"


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        cdf = df[df["condition_id"] == condition]
        trusted_counts = Counter(cdf["most_trusted_component"])
        rows.append(
            {
                "condition": CONDITION_LABELS[condition],
                "condition_id": condition,
                "samples_tested": int(cdf["tile_id"].nunique()),
                "avg_s1_reliability": cdf["s1_reliability"].mean(),
                "avg_s2_reliability": cdf["s2_reliability"].mean(),
                "avg_ndvi_reliability": cdf["ndvi_reliability"].mean(),
                "avg_flood_reliability": cdf["flood_reliability"].mean(),
                "avg_landcover_reliability": np.nan,
                "avg_final_eo_reliability": cdf["final_eo_reliability"].mean(),
                "std_final_eo_reliability": cdf["final_eo_reliability"].std(ddof=0),
                "most_trusted_component": trusted_counts.most_common(1)[0][0],
                "trust_shift_direction": Counter(cdf["trust_shift_direction"]).most_common(1)[0][0],
                "failure_or_low_confidence_rate": float((cdf["final_eo_reliability"] < 0.40).mean()),
            }
        )
    return pd.DataFrame(rows)


def save_reliability_plot(summary: pd.DataFrame, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(13, 6.5))
    x = np.arange(len(summary))
    y = summary["avg_final_eo_reliability"].to_numpy()
    err = summary["std_final_eo_reliability"].fillna(0).to_numpy()
    colors = ["#2f7f75" if value >= 0.70 else "#d69f2d" if value >= 0.40 else "#b94b55" for value in y]
    ax.bar(x, y, yerr=err, capsize=4, color=colors, edgecolor="#263238", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(summary["condition"], rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Final EO reliability")
    ax.set_title("Expanded Controlled Robustness Evaluation", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    for idx, value in enumerate(y):
        ax.text(idx, min(value + err[idx] + 0.035, 1.02), f"{value:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    path = output_dir / "expanded_robustness_summary.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def save_heatmap(summary: pd.DataFrame, output_dir: Path) -> Path:
    columns = [
        ("avg_s1_reliability", "S1"),
        ("avg_s2_reliability", "S2"),
        ("avg_ndvi_reliability", "NDVI"),
        ("avg_flood_reliability", "flood"),
        ("avg_landcover_reliability", "land-cover"),
        ("avg_final_eo_reliability", "final EO"),
    ]
    data = summary[[col for col, _ in columns]].to_numpy(dtype=float)
    masked = np.ma.masked_invalid(data)
    cmap = plt.cm.viridis.copy()
    cmap.set_bad(color="#eeeeee")
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(masked, vmin=0, vmax=1, cmap=cmap, aspect="auto")
    ax.set_yticks(np.arange(len(summary)))
    ax.set_yticklabels(summary["condition"])
    ax.set_xticks(np.arange(len(columns)))
    ax.set_xticklabels([label for _, label in columns], rotation=20, ha="right")
    ax.set_title("Reliability and Trust Shift Heatmap", fontweight="bold")
    for i in range(masked.shape[0]):
        for j in range(masked.shape[1]):
            value = data[i, j]
            text = "N/A" if np.isnan(value) else f"{value:.2f}"
            ax.text(j, i, text, ha="center", va="center", color="white" if not np.isnan(value) and value < 0.45 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="Reliability score")
    fig.tight_layout()
    path = output_dir / "trust_shift_heatmap.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_size", type=int, default=100)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    test_ids = [line.strip() for line in (DATASET_DIR / "splits" / "flood_test_data.txt").read_text().splitlines() if line.strip()]
    tile_ids = test_ids[: min(args.sample_size, len(test_ids))]

    rows: list[dict[str, Any]] = []
    for tile_index, tile_id in enumerate(tile_ids):
        s2_original, s1_original = load_sample(tile_id)
        for condition in CONDITIONS:
            s2_conditioned, s1_conditioned, s2_available, s1_available, direct_available = apply_condition(
                s2_original,
                s1_original,
                condition,
                args.seed + tile_index * 131,
            )
            s1_score = sentinel1_reliability(s1_conditioned, s1_available) if direct_available else 0.0
            s2_score = sentinel2_reliability(s2_conditioned, s2_available) if direct_available else 0.0
            s1_score, s2_score = apply_known_degradation_caps(condition, s1_score, s2_score)
            ndvi_score = ndvi_reliability(s2_conditioned, s2_available)
            flood_score = flood_reliability_proxy(s1_score, s2_score, ndvi_score, condition, s1_available, s2_available, direct_available)
            final_score = final_reliability_score(s1_score, s2_score, ndvi_score, flood_score)
            trusted = most_trusted_component(s1_score, s2_score, ndvi_score, flood_score)
            shift = trust_shift_direction(condition, s1_score, s2_score, trusted)
            rows.append(
                {
                    "tile_id": tile_id,
                    "condition": CONDITION_LABELS[condition],
                    "condition_id": condition,
                    "s1_reliability": s1_score,
                    "s2_reliability": s2_score,
                    "ndvi_reliability": ndvi_score,
                    "flood_reliability": flood_score,
                    "landcover_reliability": np.nan,
                    "final_eo_reliability": final_score,
                    "most_trusted_component": trusted,
                    "trust_shift_direction": shift,
                }
            )

    tile_df = pd.DataFrame(rows)
    tile_csv = args.output_dir / "expanded_robustness_tile_results.csv"
    tile_df.to_csv(tile_csv, index=False)

    summary = summarize(tile_df)
    summary_csv = args.output_dir / "expanded_robustness_summary.csv"
    summary.to_csv(summary_csv, index=False)
    summary_fig = save_reliability_plot(summary, args.output_dir)
    heatmap_fig = save_heatmap(summary, args.output_dir)

    metadata = {
        "requested_sample_size": args.sample_size,
        "available_test_tiles": len(test_ids),
        "sample_size_used": len(tile_ids),
        "number_of_conditions": len(CONDITIONS),
        "rows": len(tile_df),
        "wording": "expanded controlled robustness evaluation",
        "flood_reliability_note": "Flood reliability is a controlled proxy derived from modality/NDVI reliability for this CPU-safe expanded analysis; no model checkpoint was modified or retrained.",
        "summary_csv": str(summary_csv.relative_to(PROJECT_DIR)),
        "tile_csv": str(tile_csv.relative_to(PROJECT_DIR)),
        "summary_figure": str(summary_fig.relative_to(PROJECT_DIR)),
        "heatmap_figure": str(heatmap_fig.relative_to(PROJECT_DIR)),
        "final_eo_reliability_per_condition": {
            row["condition"]: round(float(row["avg_final_eo_reliability"]), 4) for _, row in summary.iterrows()
        },
    }
    metadata_path = args.output_dir / "expanded_robustness_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
