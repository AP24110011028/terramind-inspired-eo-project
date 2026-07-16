#!/usr/bin/env python3
"""Robustness/reliability validation for flood EO fusion.

This script runs a small, CPU-safe evaluation of an existing flood checkpoint
under missing/noisy modality conditions. It does not train or modify models.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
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
from scipy import stats


PROJECT_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_DIR / "sen1floods11_v1.1"
DEFAULT_CHECKPOINT = PROJECT_DIR / "output" / "terramind_tiny_sen1floods11_improved" / "checkpoints" / "best-mIoU.ckpt"
DEFAULT_RESULTS_CSV = PROJECT_DIR / "results" / "robustness_reliability_experiment.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output" / "robustness_reliability_outputs"
DEFAULT_SUMMARY = PROJECT_DIR / "docs" / "robustness_reliability_experiment_summary.md"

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
    "s2_cloud_30",
    "s2_cloud_50",
    "s1_noise_moderate",
    "s1_noise_severe",
    "s1_only",
    "s2_only",
    "fully_missing",
]


@dataclass
class PredictionResult:
    pred_mask: np.ndarray
    probabilities: np.ndarray | None
    inference_time_seconds: float
    flood_prediction_reliability: float


def read_tif(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read().astype(np.float32)


def load_sample(tile_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s2 = read_tif(DATASET_DIR / "data" / "S2L1CHand" / f"{tile_id}_S2Hand.tif")[:13]
    s1 = read_tif(DATASET_DIR / "data" / "S1GRDHand" / f"{tile_id}_S1Hand.tif")[:2]
    mask = read_tif(DATASET_DIR / "data" / "LabelHand" / f"{tile_id}_LabelHand.tif")
    if mask.ndim == 3:
        mask = mask[0]
    return s2, s1, mask.astype(np.int64)


def normalize_band(band: np.ndarray, lower: float = 2, upper: float = 98) -> np.ndarray:
    valid = np.isfinite(band)
    if not valid.any():
        return np.zeros_like(band, dtype=np.float32)
    lo, hi = np.percentile(band[valid], [lower, upper])
    if hi <= lo:
        hi = lo + 1e-6
    return np.clip((band - lo) / (hi - lo), 0, 1).astype(np.float32)


def s2_to_rgb(s2: np.ndarray) -> np.ndarray:
    return np.dstack([normalize_band(s2[3]), normalize_band(s2[2]), normalize_band(s2[1])])


def clamp01(value: float) -> float:
    return float(np.clip(value, 0, 1))


def reliability_label(score: float) -> str:
    if score >= 0.75:
        return "high"
    if score >= 0.45:
        return "medium"
    return "low"


def sentinel2_reliability(s2: np.ndarray | None, available: bool) -> float:
    if not available or s2 is None:
        return 0.0
    rgb = s2_to_rgb(s2)
    brightness = float(rgb.mean())
    contrast = float(rgb.std())
    possible_cloud_pct = float(np.all(rgb > 0.86, axis=-1).mean())
    contrast_score = clamp01(contrast / 0.22)
    cloud_penalty = clamp01(possible_cloud_pct / 0.35)
    brightness_penalty = clamp01(abs(brightness - 0.45) / 0.45)
    return clamp01(0.55 * contrast_score + 0.45 * (1 - cloud_penalty) - 0.20 * brightness_penalty)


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
    spread_quality = clamp01(1 - abs(std_intensity - 9.0) / 14.0)
    extreme_penalty = clamp01(extreme_pct / 0.12)
    return clamp01(0.45 * valid_pct + 0.35 * spread_quality + 0.20 * (1 - extreme_penalty))


def ndvi_reliability(s2: np.ndarray | None, available: bool) -> float:
    if not available or s2 is None:
        return float("nan")
    red = s2[3]
    nir = s2[7]
    ndvi = np.clip((nir - red) / (nir + red + 1e-6), -1, 1)
    valid = np.isfinite(ndvi) & (ndvi >= -1) & (ndvi <= 1)
    if not valid.any():
        return 0.0
    values = ndvi[valid]
    range_score = clamp01(float(values.max() - values.min()) / 1.4)
    return clamp01(0.65 * float(valid.mean()) + 0.35 * range_score)


def cloud_degrade_s2(s2: np.ndarray, cloud_fraction: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    degraded = s2.copy()
    _, h, w = degraded.shape
    target_pixels = int(h * w * cloud_fraction)
    covered = np.zeros((h, w), dtype=bool)
    attempts = 0
    while int(covered.sum()) < target_pixels and attempts < 200:
        attempts += 1
        patch_h = int(rng.integers(max(16, h // 10), max(17, h // 4)))
        patch_w = int(rng.integers(max(16, w // 10), max(17, w // 4)))
        y = int(rng.integers(0, max(1, h - patch_h)))
        x = int(rng.integers(0, max(1, w - patch_w)))
        covered[y : y + patch_h, x : x + patch_w] = True
    for band in range(degraded.shape[0]):
        degraded[band][covered] = max(float(np.nanpercentile(degraded[band], 99)), float(S2_MEAN[band] + 2.5 * S2_STD[band]))
    haze = rng.normal(loc=0.0, scale=0.05, size=degraded.shape).astype(np.float32)
    return np.clip(degraded * (1.0 + haze), 0, None)


def noise_degrade_s1(s1: np.ndarray, severity: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = s1.copy()
    sigma = 5.5 if severity == "moderate" else 12.0
    artifact_pct = 0.015 if severity == "moderate" else 0.045
    noisy = noisy + rng.normal(0.0, sigma, size=noisy.shape).astype(np.float32)
    artifact_mask = rng.random(size=noisy.shape) < artifact_pct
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
    if condition == "s2_cloud_30":
        return cloud_degrade_s2(s2, 0.30, seed), s1.copy(), True, True
    if condition == "s2_cloud_50":
        return cloud_degrade_s2(s2, 0.50, seed), s1.copy(), True, True
    if condition == "s1_noise_moderate":
        return s2.copy(), noise_degrade_s1(s1, "moderate", seed), True, True
    if condition == "s1_noise_severe":
        return s2.copy(), noise_degrade_s1(s1, "severe", seed), True, True
    if condition == "s1_only":
        return None, s1.copy(), False, True
    if condition == "s2_only":
        return s2.copy(), None, True, False
    if condition == "fully_missing":
        return None, None, False, False
    raise ValueError(f"Unknown condition: {condition}")


def prepare_inputs_for_mode(
    s2_conditioned: np.ndarray | None,
    s1_conditioned: np.ndarray | None,
    original_s2_shape: tuple[int, int, int],
    original_s1_shape: tuple[int, int, int],
    s2_available: bool,
    s1_available: bool,
    s2_score: float,
    s1_score: float,
    fusion_mode: str,
) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    if not s1_available and not s2_available:
        return None, None, "No S1/S2 evidence available; empty flood mask returned."

    s2_input = s2_conditioned.copy() if s2_conditioned is not None else neutral_s2(original_s2_shape)
    s1_input = s1_conditioned.copy() if s1_conditioned is not None else neutral_s1(original_s1_shape)
    explanation = "Direct degraded/missing inputs."

    if fusion_mode == "reliability_aware":
        weak = []
        if s2_available and s2_score < 0.75:
            s2_input = neutral_s2(original_s2_shape)
            weak.append("S2 neutralized")
        if s1_available and s1_score < 0.75:
            s1_input = neutral_s1(original_s1_shape)
            weak.append("S1 neutralized")
        explanation = "; ".join(weak) if weak else "All available modalities retained."

    return s2_input, s1_input, explanation


def predict(model: Any, device: torch.device, s2: np.ndarray | None, s1: np.ndarray | None, mask_shape: tuple[int, int]) -> PredictionResult:
    if s2 is None or s1 is None:
        start = time.perf_counter()
        pred = np.zeros(mask_shape, dtype=np.uint8)
        return PredictionResult(pred, None, time.perf_counter() - start, float("nan"))

    s2 = np.nan_to_num(s2[:13].astype(np.float32), nan=0.0)
    s1 = np.nan_to_num(s1[:2].astype(np.float32), nan=0.0)
    s2_norm = (s2 - S2_MEAN[:, None, None]) / S2_STD[:, None, None]
    s1_norm = (s1 - S1_MEAN[:, None, None]) / S1_STD[:, None, None]
    model_input = {
        "S2L1C": torch.from_numpy(s2_norm).unsqueeze(0).float().to(device),
        "S1GRD": torch.from_numpy(s1_norm).unsqueeze(0).float().to(device),
    }
    start = time.perf_counter()
    with torch.no_grad():
        output = model(model_input).output
        probabilities = torch.softmax(output, dim=1)[0].cpu().numpy()
    elapsed = time.perf_counter() - start
    pred_mask = probabilities.argmax(axis=0).astype(np.uint8)
    confidence = float(probabilities.max(axis=0).mean())
    flood_confidence = float(probabilities[1][pred_mask == 1].mean()) if np.any(pred_mask == 1) else 0.0
    flood_prediction_reliability = clamp01(0.7 * confidence + 0.3 * flood_confidence)
    return PredictionResult(pred_mask, probabilities, elapsed, flood_prediction_reliability)


def compute_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    valid = target != -1
    if not valid.any():
        return {"mIoU": float("nan"), "flood_IoU": float("nan"), "F1": float("nan"), "accuracy": float("nan")}
    pred_v = pred[valid].astype(np.uint8)
    target_v = target[valid].astype(np.uint8)
    ious = []
    for cls in [0, 1]:
        pred_cls = pred_v == cls
        target_cls = target_v == cls
        union = np.logical_or(pred_cls, target_cls).sum()
        inter = np.logical_and(pred_cls, target_cls).sum()
        ious.append(float(inter / union) if union else float("nan"))
    tp = np.logical_and(pred_v == 1, target_v == 1).sum()
    fp = np.logical_and(pred_v == 1, target_v == 0).sum()
    fn = np.logical_and(pred_v == 0, target_v == 1).sum()
    f1 = float((2 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    acc = float((pred_v == target_v).mean())
    return {"mIoU": float(np.nanmean(ious)), "flood_IoU": ious[1], "F1": f1, "accuracy": acc}


def final_reliability_score(s1_score: float, s2_score: float, ndvi_score: float, flood_score: float) -> float:
    parts: list[tuple[float, float]] = [(s1_score, 0.25), (s2_score, 0.25)]
    if not math.isnan(ndvi_score):
        parts.append((ndvi_score, 0.15))
    if not math.isnan(flood_score):
        parts.append((flood_score, 0.35))
    total_weight = sum(weight for _, weight in parts)
    if total_weight == 0:
        return 0.0
    return clamp01(sum(score * weight for score, weight in parts) / total_weight)


def most_trusted(s1_score: float, s2_score: float, ndvi_score: float, flood_score: float, landcover_score: float) -> str:
    items = [
        ("Sentinel-1 radar", s1_score),
        ("Sentinel-2 optical", s2_score),
    ]
    if not math.isnan(ndvi_score):
        items.append(("NDVI vegetation", ndvi_score))
    if not math.isnan(flood_score):
        items.append(("Flood prediction", flood_score))
    if not math.isnan(landcover_score):
        items.append(("Land-cover classification", landcover_score))
    if not items:
        return "No modality/task available"
    return max(items, key=lambda item: item[1])[0]


def pearson_spearman(df: pd.DataFrame) -> dict[str, float]:
    clean = df[["final EO reliability score", "actual_error"]].dropna()
    if len(clean) < 3 or clean["final EO reliability score"].nunique() < 2 or clean["actual_error"].nunique() < 2:
        return {"pearson_r": float("nan"), "pearson_p": float("nan"), "spearman_r": float("nan"), "spearman_p": float("nan")}
    pearson = stats.pearsonr(clean["final EO reliability score"], clean["actual_error"])
    spearman = stats.spearmanr(clean["final EO reliability score"], clean["actual_error"])
    return {"pearson_r": float(pearson.statistic), "pearson_p": float(pearson.pvalue), "spearman_r": float(spearman.statistic), "spearman_p": float(spearman.pvalue)}


def bootstrap_ci(values: np.ndarray, seed: int = 42, n_boot: int = 2000) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = [float(rng.choice(values, size=len(values), replace=True).mean()) for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_stats(df: pd.DataFrame) -> dict[str, float]:
    pivot = df.pivot_table(index=["tile_id", "condition"], columns="fusion_mode", values=["mIoU", "F1"], aggfunc="mean")
    out: dict[str, float] = {}
    for metric in ["mIoU", "F1"]:
        if (metric, "baseline_direct") not in pivot or (metric, "reliability_aware") not in pivot:
            out[f"{metric}_mean_delta"] = float("nan")
            out[f"{metric}_wilcoxon_p"] = float("nan")
            continue
        delta = (pivot[(metric, "reliability_aware")] - pivot[(metric, "baseline_direct")]).dropna().to_numpy()
        out[f"{metric}_mean_delta"] = float(np.mean(delta)) if len(delta) else float("nan")
        lo, hi = bootstrap_ci(delta)
        out[f"{metric}_delta_ci_low"] = lo
        out[f"{metric}_delta_ci_high"] = hi
        try:
            if len(delta) >= 2 and np.any(delta != 0):
                wilcoxon = stats.wilcoxon(delta, zero_method="wilcox", alternative="two-sided")
                out[f"{metric}_wilcoxon_p"] = float(wilcoxon.pvalue)
            else:
                out[f"{metric}_wilcoxon_p"] = float("nan")
        except ValueError:
            out[f"{metric}_wilcoxon_p"] = float("nan")
    return out


def make_plots(df: pd.DataFrame, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    order = CONDITIONS
    summary = df.groupby(["condition", "fusion_mode"], as_index=False)[["mIoU", "F1"]].mean()
    summary["condition"] = pd.Categorical(summary["condition"], categories=order, ordered=True)
    summary = summary.sort_values("condition")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharex=True)
    for metric, ax in zip(["mIoU", "F1"], axes):
        for mode, mode_df in summary.groupby("fusion_mode", observed=False):
            ax.plot(mode_df["condition"].astype(str), mode_df[metric], marker="o", label=mode)
        ax.set_title(f"{metric} degradation curve", fontweight="bold")
        ax.set_ylabel(metric)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.tick_params(axis="x", rotation=35)
    axes[0].legend()
    fig.tight_layout()
    degradation_path = output_dir / "degradation_curves.png"
    fig.savefig(degradation_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for mode, mode_df in df.groupby("fusion_mode"):
        ax.scatter(mode_df["final EO reliability score"], mode_df["actual_error"], alpha=0.75, label=mode)
    ax.set_xlabel("Final EO reliability score")
    ax.set_ylabel("Actual error (1 - mIoU)")
    ax.set_title("Reliability vs actual segmentation error", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend()
    scatter_path = output_dir / "reliability_vs_error_scatter.png"
    fig.savefig(scatter_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return degradation_path, scatter_path


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Render a small dataframe as GitHub-flavored markdown without tabulate."""
    if df.empty:
        return "_No rows._"
    render_df = df.copy()
    for col in render_df.columns:
        if pd.api.types.is_float_dtype(render_df[col]):
            render_df[col] = render_df[col].map(lambda value: "" if pd.isna(value) else f"{value:.4f}")
        else:
            render_df[col] = render_df[col].map(lambda value: "" if pd.isna(value) else str(value))
    headers = [str(col) for col in render_df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in render_df.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in render_df.columns) + " |")
    return "\n".join(lines)


def write_summary(df: pd.DataFrame, stats_dict: dict[str, float], degradation_path: Path, scatter_path: Path, summary_path: Path, sample_size: int) -> None:
    n_tiles = df["tile_id"].nunique()
    n_per_condition = df.groupby(["condition", "fusion_mode"]).size().reset_index(name="n")
    normal = df[df["condition"] == "normal_s1_s2"].groupby("fusion_mode")[["mIoU", "flood_IoU", "F1", "accuracy"]].mean()
    mode_summary = df.groupby("fusion_mode")[["mIoU", "flood_IoU", "F1", "accuracy", "final EO reliability score"]].mean()
    preliminary = n_tiles < 50
    p_value = stats_dict.get("mIoU_wilcoxon_p", float("nan"))

    text = [
        "# Robustness Reliability Experiment Summary",
        "",
        "## Purpose",
        "",
        "This experiment provides measured evidence for the Reliability-Aware Adaptive Modality Fusion claim in a **TerraMind-inspired practical research implementation for multimodal Earth Observation**. It does not claim full TerraMind reproduction.",
        "",
        "No model was retrained. Existing Sentinel-1/Sentinel-2 flood test tiles, ground-truth flood masks, and the saved flood checkpoint were used.",
        "",
        "## Sanity Run Scope",
        "",
        f"- Requested sample size: **{sample_size}**",
        f"- Unique tiles evaluated: **{n_tiles}**",
        f"- Conditions: `{', '.join(CONDITIONS)}`",
        "- Fusion modes: `baseline_direct`, `reliability_aware`",
        f"- Preliminary proof-of-concept: **{'yes' if preliminary else 'no'}**",
        "",
        "Because this run uses fewer than 50 tiles, treat the statistics as preliminary proof-of-concept evidence rather than final project-scale validation." if preliminary else "This run uses at least 50 tiles and can be treated as a fuller validation run.",
        "",
        "## n Per Condition",
        "",
        dataframe_to_markdown(n_per_condition),
        "",
        "## Normal S1+S2 Baseline",
        "",
        dataframe_to_markdown(normal.reset_index()),
        "",
        "## Overall Fusion Mode Summary",
        "",
        dataframe_to_markdown(mode_summary.reset_index()),
        "",
        "## Reliability/Error Correlation",
        "",
        f"- Pearson r between reliability and actual error: **{stats_dict.get('pearson_r', float('nan')):.4f}**, p={stats_dict.get('pearson_p', float('nan')):.4g}",
        f"- Spearman rho between reliability and actual error: **{stats_dict.get('spearman_r', float('nan')):.4f}**, p={stats_dict.get('spearman_p', float('nan')):.4g}",
        "",
        "A useful reliability score should usually be negatively correlated with actual error: high reliability should correspond to low error.",
        "",
        "## Paired Baseline vs Reliability-Aware Test",
        "",
        f"- Mean mIoU delta, reliability-aware minus baseline-direct: **{stats_dict.get('mIoU_mean_delta', float('nan')):.4f}**",
        f"- Bootstrap 95% CI for mIoU delta: **[{stats_dict.get('mIoU_delta_ci_low', float('nan')):.4f}, {stats_dict.get('mIoU_delta_ci_high', float('nan')):.4f}]**",
        f"- Wilcoxon signed-rank p-value for mIoU delta: **{p_value:.4g}**",
        f"- Mean F1 delta, reliability-aware minus baseline-direct: **{stats_dict.get('F1_mean_delta', float('nan')):.4f}**",
        f"- Bootstrap 95% CI for F1 delta: **[{stats_dict.get('F1_delta_ci_low', float('nan')):.4f}, {stats_dict.get('F1_delta_ci_high', float('nan')):.4f}]**",
        f"- Wilcoxon signed-rank p-value for F1 delta: **{stats_dict.get('F1_wilcoxon_p', float('nan')):.4g}**",
        "",
        "## Land-Cover Reliability",
        "",
        "Land-cover reliability is marked `NaN` in this experiment because EuroSAT land-cover classification is not directly applicable to Sen1Floods11 flood tiles. It was not faked.",
        "",
        "## Output Files",
        "",
        "- CSV: `results/robustness_reliability_experiment.csv`",
        f"- Degradation curves: `{degradation_path.relative_to(PROJECT_DIR)}`",
        f"- Reliability/error scatter: `{scatter_path.relative_to(PROJECT_DIR)}`",
        "",
        "## Next Step",
        "",
        "If this sanity run completed without errors, it is safe to run the full test set next from an engineering perspective. Interpret statistical strength cautiously until the full test set is evaluated.",
        "",
    ]
    summary_path.write_text("\n".join(text))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_size", type=int, default=5)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--results_csv", type=Path, default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--summary_path", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.summary_path.parent.mkdir(parents=True, exist_ok=True)

    test_ids = [line.strip() for line in (DATASET_DIR / "splits" / "flood_test_data.txt").read_text().splitlines() if line.strip()]
    tile_ids = test_ids[: args.sample_size]
    if not tile_ids:
        raise ValueError("No test tiles selected.")

    device = torch.device("cpu")
    model = terratorch.tasks.SemanticSegmentationTask.load_from_checkpoint(args.checkpoint)
    model.eval()
    model.to(device)

    rows: list[dict[str, Any]] = []
    for tile_index, tile_id in enumerate(tile_ids):
        s2_original, s1_original, gt_mask = load_sample(tile_id)
        for condition in CONDITIONS:
            s2_conditioned, s1_conditioned, s2_available, s1_available = apply_condition(
                s2_original, s1_original, condition, args.seed + tile_index
            )
            s1_score = sentinel1_reliability(s1_conditioned, s1_available)
            s2_score = sentinel2_reliability(s2_conditioned, s2_available)
            ndvi_score = ndvi_reliability(s2_conditioned, s2_available)
            landcover_score = float("nan")

            for fusion_mode in ["baseline_direct", "reliability_aware"]:
                s2_input, s1_input, fusion_note = prepare_inputs_for_mode(
                    s2_conditioned,
                    s1_conditioned,
                    s2_original.shape,
                    s1_original.shape,
                    s2_available,
                    s1_available,
                    s2_score,
                    s1_score,
                    fusion_mode,
                )
                pred = predict(model, device, s2_input, s1_input, gt_mask.shape)
                metrics = compute_metrics(pred.pred_mask, gt_mask)
                final_score = final_reliability_score(s1_score, s2_score, ndvi_score, pred.flood_prediction_reliability)
                trusted = most_trusted(s1_score, s2_score, ndvi_score, pred.flood_prediction_reliability, landcover_score)
                rows.append(
                    {
                        "tile_id": tile_id,
                        "condition": condition,
                        "fusion_mode": fusion_mode,
                        "mIoU": metrics["mIoU"],
                        "flood_IoU": metrics["flood_IoU"],
                        "F1": metrics["F1"],
                        "accuracy": metrics["accuracy"],
                        "S1 reliability": s1_score,
                        "S2 reliability": s2_score,
                        "NDVI reliability if available": ndvi_score,
                        "flood prediction reliability": pred.flood_prediction_reliability,
                        "land-cover reliability if applicable": landcover_score,
                        "final EO reliability score": final_score,
                        "most trusted modality/task": trusted,
                        "inference time seconds": pred.inference_time_seconds,
                        "fusion_note": fusion_note,
                    }
                )

    df = pd.DataFrame(rows)
    df["actual_error"] = 1.0 - df["mIoU"]
    df.to_csv(args.results_csv, index=False)

    correlation_stats = pearson_spearman(df)
    comparison_stats = paired_stats(df)
    stats_dict = {**correlation_stats, **comparison_stats}
    degradation_path, scatter_path = make_plots(df, args.output_dir)
    write_summary(df, stats_dict, degradation_path, scatter_path, args.summary_path, args.sample_size)

    metadata = {
        "sample_size": args.sample_size,
        "unique_tiles": int(df["tile_id"].nunique()),
        "results_csv": str(args.results_csv.relative_to(PROJECT_DIR)),
        "degradation_curves": str(degradation_path.relative_to(PROJECT_DIR)),
        "reliability_vs_error_scatter": str(scatter_path.relative_to(PROJECT_DIR)),
        "summary_path": str(args.summary_path.relative_to(PROJECT_DIR)),
        **stats_dict,
    }
    metadata_path = args.output_dir / "robustness_reliability_experiment_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
