from __future__ import annotations

import re
from datetime import datetime
from io import BytesIO
from pathlib import Path
from textwrap import wrap

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
EXPORT_DIR = PROJECT_ROOT / "output" / "demo_dashboard_exports"

FORMULA_TEXT = "R_final = 0.18 R_S2 + 0.18 R_S1 + 0.16 R_NDVI + 0.30 R_flood + 0.18 R_landcover"

METRICS = {
    "Flood mIoU": 0.8343,
    "Flood IoU": 0.7181,
    "Flood Accuracy": 0.9301,
    "Flood F1": 0.9053,
    "Land-cover Accuracy": 0.9802,
    "Final EO Reliability": 0.9383,
}

FLOOD_BASELINE = {
    "mIoU": 0.7848,
    "Flood IoU": 0.6402,
    "Accuracy": 0.9180,
    "F1 Score": 0.8720,
}

FLOOD_FINETUNED = {
    "mIoU": 0.8343,
    "Flood IoU": 0.7181,
    "Accuracy": 0.9301,
    "F1 Score": 0.9053,
}

DEMO_RELIABILITY_SCORES = {
    "Flood": 0.92,
    "Sentinel-1": 0.88,
    "NDVI": 0.81,
    "Land-cover": 0.79,
    "Sentinel-2": 0.72,
}

ROBUSTNESS_DEFAULTS = {
    "Normal S1 + S2": 0.8785,
    "S2 mild cloud/noise": 0.7683,
    "S2 heavy cloud/noise": 0.6663,
    "S1 mild speckle/noise": 0.8253,
    "S1 heavy speckle/noise": 0.6894,
    "Sentinel-2 missing": 0.2217,
    "Sentinel-1 missing": 0.3506,
    "Both partially degraded": 0.6900,
    "Only derived outputs available": 0.3865,
}
ROBUSTNESS_CONDITIONS = list(ROBUSTNESS_DEFAULTS.keys())

REPORT_ASSETS = [
    "output/demo_dashboard_assets/final_dashboard_demo_overview.png",
    "output/demo_dashboard_assets/software_demo_workflow.png",
    "output/demo_dashboard_assets/dashboard_overview.png",
    "output/demo_dashboard_assets/satellite_visualization_panel.png",
    "output/demo_dashboard_assets/reliability_fusion_panel.png",
    "output/demo_dashboard_assets/robustness_simulation_panel.png",
    "output/demo_dashboard_assets/metrics_summary_panel.png",
    "output/demo_dashboard_assets/final_demo_summary_panel.png",
]

VISUALIZATION_CATEGORIES = {
    "Sentinel-1 radar preview": {
        "explanation": "Radar backscatter preview from the saved Sentinel-1 output.",
        "fallbacks": [
            "output/main_geotiff_jpg_previews/individual/tile_01_sentinel1_radar.jpg",
            "OPEN_THESE_IMAGES/sample_1_Paraguay_34417_S1GRD_radar_preview.jpg",
        ],
    },
    "Sentinel-2 RGB preview": {
        "explanation": "Optical RGB preview from the saved Sentinel-2 output.",
        "fallbacks": [
            "output/main_geotiff_jpg_previews/individual/tile_01_sentinel2_rgb.jpg",
            "OPEN_THESE_IMAGES/sample_1_Paraguay_34417_S2L1C_rgb_preview.jpg",
        ],
    },
    "NDVI vegetation map": {
        "explanation": "Vegetation index preview computed from available optical bands.",
        "fallbacks": [
            "output/main_geotiff_jpg_previews/individual/tile_01_ndvi.jpg",
            "output/missing_noisy_modality_outputs/missing_noisy_modality_input_examples.png",
        ],
    },
    "Flood mask / flood overlay": {
        "explanation": "Saved flood mask or flood-related output used for interpretation.",
        "fallbacks": [
            "output/main_geotiff_jpg_previews/individual/tile_01_flood_mask.jpg",
            "OPEN_THESE_IMAGES/sample_1_Paraguay_34417_ground_truth_mask_preview.jpg",
        ],
    },
    "JRC water mask / water comparison": {
        "explanation": "Reference water mask or water comparison preview.",
        "fallbacks": [
            "output/main_geotiff_jpg_previews/individual/tile_01_jrc_water_mask.jpg",
            "OPEN_THESE_IMAGES/sample_1_Paraguay_34417_JRC_water_mask_preview.jpg",
        ],
    },
    "Land-cover prediction / land-cover preview": {
        "explanation": "Saved EuroSAT/ResNet18 land-cover prediction preview.",
        "fallbacks": [
            "output/landcover_eurosat_resnet18/prediction_examples.png",
            "output/reliability_aware_fusion_outputs/reliability_landcover_prediction_examples_resnet18.png",
        ],
    },
    "GeoTIFF preview": {
        "explanation": "Combined JPG preview created from representative GeoTIFF satellite rasters.",
        "fallbacks": [
            "output/main_geotiff_jpg_previews/tile_01_main_preview.jpg",
            "output/demo_dashboard_assets/satellite_visualization_panel.png",
        ],
    },
}

CATEGORY_ALIASES = {
    "Sentinel-1 radar preview": ["Sentinel-1 radar preview"],
    "Sentinel-2 RGB preview": ["Sentinel-2 RGB preview"],
    "NDVI vegetation map": ["NDVI vegetation map", "NDVI map"],
    "Flood mask / flood overlay": ["Flood mask / flood overlay"],
    "JRC water mask / water comparison": ["JRC water mask / water comparison", "JRC water mask comparison"],
    "Land-cover prediction / land-cover preview": ["Land-cover prediction / preview"],
    "GeoTIFF preview": ["GeoTIFF preview"],
}


def rel_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def existing(path: str) -> Path | None:
    candidate = PROJECT_ROOT / path
    return candidate if candidate.exists() else None


def first_existing(paths: list[str]) -> Path | None:
    for path in paths:
        candidate = existing(path)
        if candidate:
            return candidate
    return None


@st.cache_data
def load_csv(path: str) -> pd.DataFrame:
    candidate = PROJECT_ROOT / path
    if candidate.exists():
        return pd.read_csv(candidate)
    return pd.DataFrame()


@st.cache_data
def discover_samples() -> dict[str, dict[str, Path]]:
    samples: dict[str, dict[str, Path]] = {}

    preview_root = PROJECT_ROOT / "output" / "main_geotiff_jpg_previews"
    individual = preview_root / "individual"
    if individual.exists():
        tile_ids = sorted({p.name.split("_")[1] for p in individual.glob("tile_*_*.jpg")})
        for tile in tile_ids:
            key = f"GeoTIFF preview tile {tile}"
            samples[key] = {
                "Sentinel-1 radar preview": individual / f"tile_{tile}_sentinel1_radar.jpg",
                "Sentinel-2 RGB preview": individual / f"tile_{tile}_sentinel2_rgb.jpg",
                "NDVI map": individual / f"tile_{tile}_ndvi.jpg",
                "JRC water mask comparison": individual / f"tile_{tile}_jrc_water_mask.jpg",
                "Flood mask / overlay": individual / f"tile_{tile}_flood_mask.jpg",
                "GeoTIFF preview": preview_root / f"tile_{tile}_main_preview.jpg",
            }

    open_root = PROJECT_ROOT / "OPEN_THESE_IMAGES"
    if open_root.exists():
        pattern = re.compile(r"sample_(\d+)_(.+?)_(S1GRD_radar|S2L1C_rgb|JRC_water_mask|ground_truth_mask)_preview\.jpg$")
        grouped: dict[str, dict[str, Path]] = {}
        for path in sorted(open_root.glob("sample_*_preview.jpg")):
            match = pattern.match(path.name)
            if not match:
                continue
            sample_num, tile_name, kind = match.groups()
            key = f"Saved output sample {sample_num}: {tile_name}"
            label = {
                "S1GRD_radar": "Sentinel-1 radar preview",
                "S2L1C_rgb": "Sentinel-2 RGB preview",
                "JRC_water_mask": "JRC water mask comparison",
                "ground_truth_mask": "Flood mask / overlay",
            }[kind]
            grouped.setdefault(key, {})[label] = path
        samples.update(grouped)

    landcover = existing("output/landcover_eurosat_resnet18/prediction_examples.png")
    for paths in samples.values():
        if landcover:
            paths["Land-cover prediction / preview"] = landcover

    return {
        key: {label: path for label, path in paths.items() if path.exists()}
        for key, paths in samples.items()
        if any(path.exists() for path in paths.values())
    }


def image_or_note(path: Path | None, caption: str) -> None:
    if path and path.exists():
        st.image(str(path), caption=f"{caption} - {rel_path(path)}", use_container_width=True)
    else:
        st.info(f"{caption} is not available for this selected sample.")


def grouped_visual_previews(sample_paths: dict[str, Path] | None = None) -> dict[str, Path | None]:
    sample_paths = sample_paths or {}
    grouped: dict[str, Path | None] = {}
    for category, info in VISUALIZATION_CATEGORIES.items():
        selected_path = None
        for alias in CATEGORY_ALIASES.get(category, [category]):
            candidate = sample_paths.get(alias)
            if candidate and candidate.exists():
                selected_path = candidate
                break
        if selected_path is None:
            selected_path = first_existing(info["fallbacks"])
        grouped[category] = selected_path
    return grouped


def render_preview_card(category: str, path: Path | None) -> None:
    info = VISUALIZATION_CATEGORIES[category]
    st.markdown(f"**{category}**")
    st.caption(f"{info['explanation']} Label: saved output preview.")
    if path and path.exists():
        st.image(str(path), use_container_width=True)
        st.caption(rel_path(path))
    else:
        st.info("No saved preview found for this component.")


def bar_chart(title: str, labels: list[str], values: list[float], ylabel: str, color: str = "#2f7f75") -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    bars = ax.bar(labels, values, color=color)
    ax.set_ylim(0, max(1.0, max(values) * 1.15))
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", rotation=22)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def highlighted_bar_chart(
    title: str,
    labels: list[str],
    values: list[float],
    selected_label: str,
    ylabel: str,
) -> None:
    colors = ["#2f7f75" if label == selected_label else "#b8c2cc" for label in labels]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    bars = ax.bar(labels, values, color=colors)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", rotation=25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.4f}", ha="center", fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def grouped_bar_chart(
    title: str,
    labels: list[str],
    old_values: list[float],
    new_values: list[float],
    old_label: str,
    new_label: str,
) -> None:
    x = range(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.bar([i - width / 2 for i in x], old_values, width=width, label=old_label, color="#8a8f98")
    ax.bar([i + width / 2 for i in x], new_values, width=width, label=new_label, color="#2f7f75")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylim(0, max(1.0, max(new_values + old_values) * 1.15))
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def robustness_df() -> pd.DataFrame:
    df = load_csv("output/expanded_robustness_evaluation/expanded_robustness_summary.csv")
    if not df.empty:
        return df
    return pd.DataFrame(
        {
            "condition": list(ROBUSTNESS_DEFAULTS.keys()),
            "avg_final_eo_reliability": list(ROBUSTNESS_DEFAULTS.values()),
            "most_trusted_component": [trusted_component_for_condition(c) for c in ROBUSTNESS_DEFAULTS],
            "trust_shift_direction": ["controlled reliability behavior"] * len(ROBUSTNESS_DEFAULTS),
        }
    )


def confidence_label(reliability: float) -> tuple[str, str]:
    if reliability >= 0.75:
        return "High", "System confidence is high under this condition."
    if reliability >= 0.50:
        return "Medium", "System confidence is moderate; some modality degradation is affecting reliability."
    return "Low", "System confidence is low; important modality information may be missing or unreliable."


def trusted_component_for_condition(condition: str) -> str:
    if condition in {"S2 mild cloud/noise", "S2 heavy cloud/noise", "Sentinel-2 missing"}:
        return "Depend more on Sentinel-1, NDVI, and flood outputs."
    if condition in {"S1 mild speckle/noise", "S1 heavy speckle/noise", "Sentinel-1 missing"}:
        return "Depend more on Sentinel-2, NDVI, and land-cover outputs."
    if condition == "Both partially degraded":
        return "Use caution; reliability is reduced."
    if condition == "Only derived outputs available":
        return "Use only as low-confidence support."
    return "Use the full S1, S2, NDVI, flood, and land-cover evidence together."


def selected_condition_row(robust: pd.DataFrame, condition: str) -> tuple[float, str, str]:
    if robust.empty or "condition" not in robust.columns:
        return ROBUSTNESS_DEFAULTS.get(condition, 0.0), trusted_component_for_condition(condition), "controlled demo fallback"

    matches = robust[robust["condition"] == condition]
    if matches.empty:
        return ROBUSTNESS_DEFAULTS.get(condition, 0.0), trusted_component_for_condition(condition), "controlled demo fallback"

    row = matches.iloc[0]
    reliability = ROBUSTNESS_DEFAULTS.get(condition, float(row.get("avg_final_eo_reliability", 0.0)))
    trusted = str(row.get("most_trusted_component", trusted_component_for_condition(condition)))
    shift = str(row.get("trust_shift_direction", "controlled reliability behavior"))
    if not trusted or trusted.lower() == "nan":
        trusted = trusted_component_for_condition(condition)
    return reliability, trusted, shift


def condition_message(condition: str, reliability: float, trusted: str, shift: str) -> str:
    level, action = confidence_label(reliability)
    return (
        f"Condition: {condition}\n"
        f"Final EO reliability: {reliability:.4f}\n"
        f"Confidence label: {level}\n"
        f"Trusted component suggestion: {trusted}\n"
        f"Trust shift: {shift}\n"
        f"Interpretation: {action}\n"
    )


def reliability_ranking_df() -> pd.DataFrame:
    ranked = pd.DataFrame(
        sorted(DEMO_RELIABILITY_SCORES.items(), key=lambda item: item[1], reverse=True),
        columns=["Component", "Demo reliability"],
    )
    ranked.insert(0, "Rank", range(1, len(ranked) + 1))
    total = float(ranked["Demo reliability"].sum())
    ranked["Normalized trust weight"] = ranked["Demo reliability"] / total
    return ranked


def render_header() -> None:
    st.title("TerraMind-Inspired Reliability-Aware EO Dashboard")
    st.caption("TerraMind-inspired practical downstream EO dashboard using saved project outputs.")
    st.info(
        "Safe scope: this dashboard is a practical downstream demo. It does not claim full TerraMind reproduction, "
        "SOTA performance, calibrated uncertainty, or a full benchmark."
    )


def render_guided_demo_intro() -> None:
    st.header("Guided Sir Demo")
    st.write(
        "Use this mode as a short, presentation-ready path through the TerraMind-inspired practical downstream EO dashboard."
    )
    with st.expander("Demo Script for Sir", expanded=True):
        st.write(
            "Sir, our system is inspired by TerraMind, but we are not reproducing the full foundation model. "
            "We built a practical downstream EO pipeline. It combines flood segmentation, NDVI analysis, "
            "water-mask comparison, land-cover classification, and reliability-aware fusion. The dashboard "
            "shows how the system changes trust when Sentinel-1 or Sentinel-2 becomes noisy or missing."
        )
    with st.expander("What Not to Claim"):
        st.write("- Do not claim full TerraMind reproduction.")
        st.write("- Do not claim full real-world robustness benchmark.")
        st.write("- Do not claim calibrated Bayesian uncertainty.")
        st.write("- Do not claim SOTA.")
        st.write("- Do not claim upload mode performs full inference unless connected to actual model outputs.")
    st.info(
        "Key numbers to mention:\n"
        "- Flood IoU improved 0.6402 to 0.7181\n"
        "- mIoU improved 0.7848 to 0.8343\n"
        "- Land-cover accuracy improved 89.06% to 98.02%\n"
        "- Final EO reliability improved 0.9062 to 0.9383\n"
        "- Robustness evaluation used 90 tiles, 9 conditions, 810 rows\n"
        "- Overconfidence penalty reduced compared with equal-weight fusion"
    )


def render_guided_step(step: int, title: str, explanation: str) -> None:
    st.markdown(f"### Step {step}: {title}")
    st.caption(explanation)


def render_overview() -> None:
    st.header("Project Overview")
    st.write(
        "The dashboard brings together the implemented EO outputs: flood segmentation, EuroSAT land-cover "
        "classification, reliability-aware adaptive fusion, and expanded controlled robustness behavior."
    )
    cols = st.columns(3)
    cols[0].metric("Flood mIoU", f"{METRICS['Flood mIoU']:.4f}", "+0.0495")
    cols[1].metric("Land-cover accuracy", "98.02%", "+8.96 pp")
    cols[2].metric("Final EO reliability", f"{METRICS['Final EO Reliability']:.4f}", "+0.0321")


def render_sample_grid(sample_name: str, samples: dict[str, dict[str, Path]]) -> None:
    st.header("Satellite Visualization Panel")
    st.write(
        "This panel visualizes saved outputs generated by the implemented EO pipeline. "
        "It is meant for demo and interpretation."
    )
    if not samples or sample_name not in samples:
        st.warning("No saved preview samples were found. Check output/main_geotiff_jpg_previews or OPEN_THESE_IMAGES.")
        grouped = grouped_visual_previews()
        cols = st.columns(3)
        for index, (category, path) in enumerate(grouped.items()):
            with cols[index % 3]:
                render_preview_card(category, path)
        return

    paths = samples[sample_name]
    st.subheader(sample_name)
    grouped = grouped_visual_previews(paths)
    cols = st.columns(3)
    for index, (category, path) in enumerate(grouped.items()):
        with cols[index % 3]:
            render_preview_card(category, path)


def render_upload_panel() -> str:
    st.header("Upload Preview Image")
    st.warning(
        "Upload mode is for visualization only. The dashboard does not run model inference on uploaded images, "
        "and it should not be presented as a new prediction."
    )
    uploaded = st.file_uploader("Upload a PNG/JPG/JPEG preview image", type=["png", "jpg", "jpeg"])
    uploaded_name = "No uploaded image"
    if uploaded is not None:
        uploaded_name = uploaded.name
        image = Image.open(uploaded)
        st.image(image, caption=f"Uploaded preview: {uploaded.name}", use_container_width=True)
        st.info(
            "Placeholder interpretation: this preview can be discussed visually, but reliability and task metrics "
            "shown below still come from the saved controlled project outputs."
        )
    else:
        st.info("Upload an image to preview it here. Existing dashboard metrics remain unchanged.")
    return uploaded_name


def render_metrics() -> None:
    st.header("Metrics Panel")
    metric_cols = st.columns(6)
    metric_cols[0].metric("Flood mIoU", "0.8343")
    metric_cols[1].metric("Flood IoU", "0.7181")
    metric_cols[2].metric("Flood Accuracy", "0.9301")
    metric_cols[3].metric("Flood F1", "0.9053")
    metric_cols[4].metric("Land-cover Acc.", "98.02%")
    metric_cols[5].metric("EO Reliability", "0.9383")


def render_final_interpretation(condition: str, reliability: float, trusted_component: str, trust_shift: str) -> None:
    st.header("Final Interpretation")
    label, message = confidence_label(reliability)
    cols = st.columns(3)
    cols[0].metric("Selected condition", condition)
    cols[1].metric("Confidence level", label)
    cols[2].metric("Reliability", f"{reliability:.4f}")
    if label == "Low":
        st.error(message)
    elif label == "Medium":
        st.warning(message)
    else:
        st.success(message)
    st.write(f"Trusted component guidance: {trusted_component}")
    st.caption(f"Trust shift: {trust_shift}")


def render_reliability_panel() -> pd.DataFrame:
    st.header("Reliability-Aware Fusion")
    st.write(
        "This panel shows how the dashboard explains reliability-aware fusion: each component receives a "
        "reliability score, the scores are ranked, and stronger components receive more interpretive trust."
    )
    st.latex(r"R_{final} = 0.18R_{S2} + 0.18R_{S1} + 0.16R_{NDVI} + 0.30R_{flood} + 0.18R_{landcover}")
    st.metric("Confirmed final EO reliability", f"{METRICS['Final EO Reliability']:.4f}")

    score_df = reliability_ranking_df()

    display_df = score_df.copy()
    display_df["Demo reliability"] = display_df["Demo reliability"].map(lambda value: f"{value:.2f}")
    display_df["Normalized trust weight"] = display_df["Normalized trust weight"].map(lambda value: f"{value:.3f}")

    table_col, chart_col = st.columns([1.15, 1.0])
    with table_col:
        st.subheader("Trusted Component Ranking")
        st.dataframe(display_df, use_container_width=True, hide_index=True)
    with chart_col:
        bar_chart(
            "Example reliability scores",
            score_df["Component"].tolist(),
            score_df["Demo reliability"].astype(float).tolist(),
            "Reliability score",
            color="#2f7f75",
        )

    st.caption(
        "These dashboard reliability values are illustrative/demo ranking values. Confirmed experimental results "
        "are reported separately in the results tables."
    )
    top = score_df.iloc[0]
    st.success(
        f"Rank 1 trusted component: {top['Component']} ({top['Demo reliability']:.2f}). "
        "The system gives more influence to components with higher reliability and reduces trust in degraded or missing components."
    )
    st.warning(
        "Safe limitation: current reliability estimation is heuristic/rule-based and not a fully learned calibrated uncertainty model."
    )
    return score_df


def render_robustness_panel(robust: pd.DataFrame, condition: str) -> tuple[str, float, str, str]:
    st.header("Missing / Noisy Modality Robustness Simulation")
    st.write(
        "Select a controlled modality condition to see how final EO reliability changes under missing, cloudy, "
        "or noisy inputs."
    )
    selected_index = ROBUSTNESS_CONDITIONS.index(condition) if condition in ROBUSTNESS_CONDITIONS else 0
    condition = st.selectbox("Select robustness condition", ROBUSTNESS_CONDITIONS, index=selected_index)
    reliability, trusted_component, trust_shift = selected_condition_row(robust, condition)
    label, warning = confidence_label(reliability)

    sim_cols = st.columns(3)
    sim_cols[0].metric("Selected condition", condition)
    sim_cols[1].metric("Final EO reliability", f"{reliability:.4f}")
    sim_cols[2].metric("Confidence", label)

    if label == "Low":
        st.error(warning)
    elif label == "Medium":
        st.warning(warning)
    else:
        st.success(warning)

    st.text(condition_message(condition, reliability, trusted_component, trust_shift))

    highlighted_bar_chart(
        "Expanded controlled robustness reliability by condition",
        ROBUSTNESS_CONDITIONS,
        [ROBUSTNESS_DEFAULTS[label] for label in ROBUSTNESS_CONDITIONS],
        condition,
        "Final EO reliability",
    )
    st.caption("This is an expanded controlled robustness evaluation, not a full real-world robustness benchmark.")
    return condition, reliability, trusted_component, trust_shift


def render_charts(robust: pd.DataFrame) -> None:
    st.header("Result Charts")
    fusion_quality = load_csv("output/fusion_behavior_quality_analysis/fusion_behavior_quality_scores.csv")

    chart_cols = st.columns(2)
    with chart_cols[0]:
        grouped_bar_chart(
            "Flood baseline vs fine-tuned metrics",
            list(FLOOD_BASELINE.keys()),
            list(FLOOD_BASELINE.values()),
            list(FLOOD_FINETUNED.values()),
            "Baseline",
            "Fine-tuned",
        )
    with chart_cols[1]:
        bar_chart(
            "Land-cover CNN vs ResNet18 accuracy",
            ["CNN", "ResNet18"],
            [0.8906, 0.9802],
            "Accuracy",
            color="#4c6fb3",
        )

    chart_cols2 = st.columns(2)
    with chart_cols2[0]:
        if not robust.empty:
            bar_chart(
                "Robustness reliability by condition",
                robust["condition"].tolist(),
                robust["avg_final_eo_reliability"].astype(float).tolist(),
                "Final EO reliability",
                color="#2f7f75",
            )
        image_or_note(existing("output/expanded_robustness_evaluation/expanded_robustness_summary.png"), "Saved expanded robustness chart")
    with chart_cols2[1]:
        if not fusion_quality.empty:
            bar_chart(
                "Overconfidence penalty comparison",
                fusion_quality["fusion_method"].tolist(),
                fusion_quality["avg_overconfidence_penalty"].astype(float).tolist(),
                "Penalty lower is better",
                color="#b94b55",
            )
        image_or_note(existing("output/fusion_behavior_quality_analysis/overconfidence_penalty_comparison.png"), "Saved overconfidence penalty chart")


def render_report_assets() -> None:
    st.header("Use in Report/PPT")
    rows = []
    for asset in REPORT_ASSETS:
        path = PROJECT_ROOT / asset
        rows.append({"Asset path": asset, "Available": "yes" if path.exists() else "missing"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    preview_cols = st.columns(2)
    with preview_cols[0]:
        image_or_note(existing("output/demo_dashboard_assets/final_dashboard_demo_overview.png"), "Final dashboard demo overview")
    with preview_cols[1]:
        image_or_note(existing("output/demo_dashboard_assets/software_demo_workflow.png"), "Software demo workflow")


def build_export_summary(
    mode: str,
    sample_name: str,
    condition: str,
    reliability: float,
    trusted_component: str,
    trust_shift: str,
    ranking: pd.DataFrame,
) -> str:
    ranking_text = "\n".join(
        f"- Rank {int(row['Rank'])}: {row['Component']}, {float(row['Demo reliability']):.2f}"
        for _, row in ranking.iterrows()
    )
    level, warning = confidence_label(reliability)
    return f"""# TerraMind-Inspired EO Dashboard Export

Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Demo Context

- Selected mode: {mode}
- Selected sample: {sample_name}
- Selected robustness condition: {condition}
- Selected robustness reliability: {reliability:.4f}
- Confidence label: {level}
- Trusted component suggestion: {trusted_component}
- Trust shift: {trust_shift}

## Key Metrics

- Flood mIoU: 0.8343
- Flood IoU: 0.7181
- Flood Accuracy: 0.9301
- Flood F1: 0.9053
- Land-cover Accuracy: 98.02%
- Final EO Reliability: 0.9383

## Reliability Formula

```text
{FORMULA_TEXT}
```

## Demo Trusted Component Ranking

{ranking_text}

## Interpretation

{warning}

Trusted component guidance: {trusted_component}

## Safe Limitation Note

This dashboard is a practical TerraMind-inspired downstream EO demo using saved outputs. It is not a full TerraMind foundation model reproduction.
"""


def save_text_export(text: str, suffix: str) -> Path:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = EXPORT_DIR / f"demo_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{suffix}"
    path.write_text(text, encoding="utf-8")
    return path


def make_pdf_bytes(text: str) -> bytes | None:
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
    except Exception:
        return None

    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    y = height - 50
    pdf.setTitle("TerraMind-Inspired EO Dashboard Export")
    pdf.setFont("Helvetica", 10)
    for line in text.splitlines():
        if not line.strip():
            y -= 10
            continue
        for wrapped in wrap(line, width=95) or [""]:
            if y < 50:
                pdf.showPage()
                pdf.setFont("Helvetica", 10)
                y = height - 50
            pdf.drawString(40, y, wrapped)
            y -= 13
    pdf.save()
    return buffer.getvalue()


def save_pdf_export(pdf_bytes: bytes) -> Path:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = EXPORT_DIR / f"demo_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    path.write_bytes(pdf_bytes)
    return path


def render_export_panel(
    mode: str,
    sample_name: str,
    condition: str,
    reliability: float,
    trusted_component: str,
    trust_shift: str,
    ranking: pd.DataFrame,
) -> None:
    st.header("Export Demo Result")
    summary_text = build_export_summary(mode, sample_name, condition, reliability, trusted_component, trust_shift, ranking)
    pdf_bytes = make_pdf_bytes(summary_text)

    export_cols = st.columns(3)
    with export_cols[0]:
        st.download_button(
            "Export as Markdown",
            data=summary_text,
            file_name=f"demo_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
            mime="text/markdown",
        )
        if st.button("Save Markdown to output folder"):
            path = save_text_export(summary_text, "md")
            st.success(f"Saved: {rel_path(path)}")
    with export_cols[1]:
        st.download_button(
            "Export as TXT",
            data=summary_text,
            file_name=f"demo_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
        )
        if st.button("Save TXT to output folder"):
            path = save_text_export(summary_text, "txt")
            st.success(f"Saved: {rel_path(path)}")
    with export_cols[2]:
        if pdf_bytes is not None:
            st.download_button(
                "Export as PDF",
                data=pdf_bytes,
                file_name=f"demo_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                mime="application/pdf",
            )
            if st.button("Save PDF to output folder"):
                path = save_pdf_export(pdf_bytes)
                st.success(f"Saved: {rel_path(path)}")
        else:
            st.info("PDF export needs reportlab. Markdown and TXT export are available.")

    st.subheader("PNG report-ready assets")
    st.write("Direct dashboard screenshot export is not forced. Use these existing PNG assets for report/PPT visuals:")
    png_rows = []
    for asset in [
        "output/demo_dashboard_assets/final_dashboard_demo_overview.png",
        "output/demo_dashboard_assets/software_demo_workflow.png",
    ]:
        path = PROJECT_ROOT / asset
        png_rows.append({"PNG asset": asset, "Available": "yes" if path.exists() else "missing"})
    st.dataframe(pd.DataFrame(png_rows), use_container_width=True, hide_index=True)
    st.caption(f"Export folder: {rel_path(EXPORT_DIR)}")


def main() -> None:
    st.set_page_config(page_title="TerraMind-Inspired EO Dashboard", page_icon=None, layout="wide")
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    samples = discover_samples()
    robust = robustness_df()
    condition_options = ROBUSTNESS_CONDITIONS

    with st.sidebar:
        st.header("Demo Mode")
        mode = st.radio("Choose dashboard mode", ["Guided Sir Demo", "Explore Saved Outputs", "Upload Preview Image"])
        st.divider()
        sample_name = st.selectbox("Select saved sample", sorted(samples.keys()) if samples else ["No preview samples found"])
        condition = st.selectbox("Robustness condition", condition_options)
        st.divider()
        st.caption("Uses existing saved outputs only. No training or checkpoint changes.")

    render_header()
    if mode == "Guided Sir Demo":
        render_guided_demo_intro()
        render_guided_step(
            1,
            "Project Overview",
            "This is a TerraMind-inspired practical downstream EO system, not a full TerraMind reproduction.",
        )
        render_overview()
        render_guided_step(
            2,
            "Input Modalities",
            "Show Sentinel-1, Sentinel-2, NDVI, JRC water mask, and EuroSAT land-cover inputs using saved previews.",
        )
        render_sample_grid(sample_name, samples)
        render_guided_step(
            3,
            "Task Outputs",
            "Show flood segmentation, NDVI map, water comparison, and land-cover classification outputs.",
        )
        render_metrics()
        render_charts(robust)
        render_guided_step(
            4,
            "Reliability-Aware Fusion",
            "Show the reliability formula, reliability scores, and trusted component ranking.",
        )
        ranking = render_reliability_panel()
        render_guided_step(
            5,
            "Robustness Simulation",
            "Select a missing/noisy modality condition and observe the final reliability score.",
        )
        condition, reliability, trusted_component, trust_shift = render_robustness_panel(robust, condition)
        render_guided_step(
            6,
            "Final Interpretation",
            "Summarize the selected condition, confidence level, trusted components, and warning if needed.",
        )
        render_final_interpretation(condition, reliability, trusted_component, trust_shift)
        render_guided_step(
            7,
            "Export Summary",
            "Export the selected demo result as Markdown, TXT, or PDF for viva/report notes.",
        )
        render_export_panel(mode, sample_name, condition, reliability, trusted_component, trust_shift, ranking)
        render_report_assets()
        return
    elif mode == "Explore Saved Outputs":
        render_overview()
        st.header("Available Saved Output Groups")
        st.write(f"Discovered {len(samples)} saved sample groups.")
        render_sample_grid(sample_name, samples)
    else:
        render_overview()
        sample_name = render_upload_panel()

    render_metrics()
    ranking = render_reliability_panel()
    condition, reliability, trusted_component, trust_shift = render_robustness_panel(robust, condition)
    render_charts(robust)
    render_report_assets()
    render_export_panel(mode, sample_name, condition, reliability, trusted_component, trust_shift, ranking)


if __name__ == "__main__":
    main()
