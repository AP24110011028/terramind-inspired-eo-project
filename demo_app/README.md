# TerraMind-Inspired EO Demo Dashboard

This Streamlit app presents saved outputs from the TerraMind-inspired practical downstream EO project.

## How To Run

From the project root:

```bash
pip install streamlit pandas matplotlib pillow reportlab
streamlit run demo_app/app.py
```

If using the project Conda environment:

```bash
/opt/anaconda3/envs/satellite/bin/python -m streamlit run demo_app/app.py
```

`reportlab` is used only for optional PDF export. If it is not installed, Markdown and TXT export still work.

## What It Shows

- Project overview and safe scope note.
- Sidebar `Demo Mode` selector:
  - `Guided Sir Demo`
  - `Explore Saved Outputs`
  - `Upload Preview Image`
- Guided Sir Demo mode with a seven-step presentation flow, demo script, key numbers, and what-not-to-claim section.
- Sample selection using saved JPG/PNG satellite previews.
- Clean satellite visualization grid with:
  - Sentinel-1 radar preview
  - Sentinel-2 RGB preview
  - NDVI vegetation map
  - Flood mask / flood overlay
  - JRC water mask / water comparison
  - Land-cover prediction / land-cover preview
  - GeoTIFF preview
- Flood segmentation metrics after fine-tuning.
- EuroSAT ResNet18 land-cover accuracy.
- Reliability-aware fusion panel with:
  - weighted final reliability formula,
  - confirmed final EO reliability value,
  - illustrative/demo reliability scores,
  - trusted component ranking table,
  - normalized trust weights,
  - reliability score bar chart,
  - safe limitation note.
- Interactive missing/noisy modality robustness simulation for 9 expanded controlled conditions.
- Charts for flood improvement, land-cover improvement, robustness reliability, and overconfidence penalty.
- `Export Demo Result` section with Markdown, TXT, and optional PDF summaries for the selected demo condition.

If a selected sample does not have every preview type, the dashboard shows either the best available saved preview or a clear placeholder. This keeps the demo stable without claiming missing outputs exist.

## Guided Sir Demo Mode

Use `Guided Sir Demo` for viva/presentation. It follows this flow:

1. Project Overview
2. Input Modalities
3. Task Outputs
4. Reliability-Aware Fusion
5. Robustness Simulation
6. Final Interpretation
7. Export Summary

Demo script:

```text
Sir, our system is inspired by TerraMind, but we are not reproducing the full foundation model. We built a practical downstream EO pipeline. It combines flood segmentation, NDVI analysis, water-mask comparison, land-cover classification, and reliability-aware fusion. The dashboard shows how the system changes trust when Sentinel-1 or Sentinel-2 becomes noisy or missing.
```

Key numbers to mention:

- Flood IoU improved `0.6402` to `0.7181`
- mIoU improved `0.7848` to `0.8343`
- Land-cover accuracy improved `89.06%` to `98.02%`
- Final EO reliability improved `0.9062` to `0.9383`
- Robustness evaluation used `90` tiles, `9` conditions, `810` rows
- Overconfidence penalty reduced compared with equal-weight fusion

## Upload Preview Mode

Upload mode accepts `.png`, `.jpg`, and `.jpeg` preview images. It is visualization-only:

- no model inference is run,
- no checkpoint is loaded or modified,
- uploaded images are not used to claim new predictions,
- dashboard metrics still come from saved project outputs.

## Reliability-Aware Fusion Panel

The dashboard shows:

```text
R_final = 0.18 R_S2 + 0.18 R_S1 + 0.16 R_NDVI + 0.30 R_flood + 0.18 R_landcover
```

Confirmed final EO reliability:

```text
0.9383
```

The trusted component ranking uses illustrative dashboard values:

| Rank | Component | Demo Reliability |
|---:|---|---:|
| 1 | Flood | 0.92 |
| 2 | Sentinel-1 | 0.88 |
| 3 | NDVI | 0.81 |
| 4 | Land-cover | 0.79 |
| 5 | Sentinel-2 | 0.72 |

The dashboard explicitly notes that these values are illustrative/demo ranking values. Confirmed experimental results are reported separately in the result tables. Current reliability estimation is heuristic/rule-based and not a fully learned calibrated uncertainty model.

## Missing / Noisy Modality Robustness Simulation

The dashboard includes an interactive condition selector for the expanded controlled robustness evaluation:

| Condition | Final EO Reliability |
|---|---:|
| Normal S1 + S2 | 0.8785 |
| S2 mild cloud/noise | 0.7683 |
| S2 heavy cloud/noise | 0.6663 |
| S1 mild speckle/noise | 0.8253 |
| S1 heavy speckle/noise | 0.6894 |
| Sentinel-2 missing | 0.2217 |
| Sentinel-1 missing | 0.3506 |
| Both partially degraded | 0.6900 |
| Only derived outputs available | 0.3865 |

For the selected condition, the dashboard shows the final EO reliability score, confidence label, automatic interpretation, trusted component suggestion, and a highlighted bar chart across all 9 conditions.

Confidence labels:

- High: score >= 0.75
- Medium: 0.50 <= score < 0.75
- Low: score < 0.50

Safe note:

```text
This is an expanded controlled robustness evaluation, not a full real-world robustness benchmark.
```

## Export Demo Result

The dashboard can save demo summaries to:

```text
output/demo_dashboard_exports/
```

Generated files use timestamped names:

```text
demo_summary_YYYYMMDD_HHMMSS.md
demo_summary_YYYYMMDD_HHMMSS.txt
demo_summary_YYYYMMDD_HHMMSS.pdf
```

The exported summary includes:

- selected demo mode,
- selected sample or uploaded filename,
- selected missing/noisy condition,
- selected robustness reliability,
- confidence label,
- key flood, land-cover, and EO reliability metrics,
- reliability fusion formula,
- demo trusted component ranking,
- final interpretation,
- safe limitation note.

If direct PNG dashboard export is not needed, use the existing report-ready PNG assets:

```text
output/demo_dashboard_assets/final_dashboard_demo_overview.png
output/demo_dashboard_assets/software_demo_workflow.png
```

## Safe Limitations

- This is a TerraMind-inspired practical EO dashboard, not a full TerraMind reproduction.
- It uses existing saved outputs and metrics only.
- It does not train models or modify checkpoints.
- Reliability scores are heuristic/rule-based or controlled prototype values, not calibrated uncertainty.
- The robustness evaluation is controlled and should not be called a full benchmark.
