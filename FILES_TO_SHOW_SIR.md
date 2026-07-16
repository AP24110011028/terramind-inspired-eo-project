# Files To Show Sir

This project folder is cleaned for demo/execution. Use this file if sir asks what each folder is for.

## Main File To Open

```text
notebooks/execution.ipynb
```

This is the live VS Code/Jupyter execution notebook. It shows dataset split information, satellite input previews, saved metrics, reliability calculation, robustness table, and safe explanation.

## Important Folders

| Folder | Purpose |
|---|---|
| `sen1floods11_v1.1/` | Sen1Floods11 dataset files and train/valid/test split text files. |
| `datasets/` | Dataset organization folder for project data references. |
| `configs/` | TerraTorch/TerraMind flood segmentation training and fine-tuning configuration files. |
| `scripts/` | Python scripts for training/evaluation/demo prediction generation. |
| `output/` | Saved model outputs, checkpoints, metrics, charts, dashboards, and preview images. |
| `results/` | Final CSV result tables used by the execution notebook. |
| `demo_app/` | Streamlit dashboard app. Use only if sir asks for interactive dashboard. |
| `OPEN_THESE_IMAGES/` | Simple preview images for quickly showing Sentinel-1, Sentinel-2, JRC water mask, and flood masks. |
| `assets/` | Project architecture/reference image asset. |
| `report_final_figures/` | Report-ready figures regenerated from saved outputs. |
| `report_sir/` | Report workspace folder. Not needed for live execution unless sir asks. |

## Training Files

Land-cover training:

```text
scripts/train/train_landcover_eurosat.py
scripts/train/train_landcover_eurosat_resnet18.py
```

Flood segmentation configs:

```text
configs/terramind_v1_tiny_sen1floods11_improved.yaml
configs/terramind_v1_tiny_sen1floods11_flood_continue_lr1e5_20ep.yaml
```

## Final Results To Mention

- Flood IoU improved `0.6402` to `0.7181`
- mIoU improved `0.7848` to `0.8343`
- Land-cover accuracy improved `89.06%` to `98.02%`
- Final EO reliability improved `0.9062` to `0.9383`
- Robustness evaluation used `90` tiles, `9` conditions, `810` rows

## Safe Wording

```text
TerraMind-inspired practical downstream EO system.
```

Do not claim full TerraMind reproduction, SOTA, calibrated Bayesian uncertainty, or a full real-world robustness benchmark.
