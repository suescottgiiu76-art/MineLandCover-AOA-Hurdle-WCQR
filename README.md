# MineLandCover-AOA-Hurdle-WCQR

Official reproducibility repository for:
**"Shift-Aware Hurdle Quantile Regression and Weighted Conformal Calibration for Cross-Continental Prediction of Mining Land-Cover Transitions"**

## Overview
This repository contains the complete training, evaluation, ablation, 100 km paired spatial-block bootstrap (`B = 2,000`), and 300 DPI plotting code for:
- **Route A (`AOA-Hurdle-WCQR`)**: Area-of-Applicability (AOA) gated log-residual shrinkage anchored to the 5-year historical mean (`H5`), exact analytical zero-inflated hurdle quantile inversion, CatBoost-MAE residual refinement, and probability-stratified density-ratio weighted conformalized quantile regression (WCQR).
- **Route B (`Shift-Aware Hurdle-Net`)**: End-to-end PyTorch multi-quantile zero-inflated neural benchmark trained in BF16 on GPU.

## Repository Structure
- `code/` — All 8 training/calibration/evaluation/bootstrap Python scripts (`route_ab_models.py`, `route_ab_catboost.py`, `route_ab_accelerated_compute.py`, `run_route_ab.py`, `run_route_ab_accelerated.py`, `run_route_ab_final.py`, `route_ab_report.py`, `route_ab_final_report.py`) plus `generate_all_figures.py`.
- `protocol/` — Frozen experimental protocols (`Frozen_Protocol.md`, `Accelerated_Protocol.md`, `Final_Comparison_Protocol.md`).
- `results/` — Frozen 20-seed macro, per-region, multi-year panel, ablation, and paired 100 km block bootstrap summary tables (`01`–`07`, `CatBoost_MAE_paired_acceptance.csv`, `MANIFEST_SHA256.json`).
- `figures/` — Publication-ready 300 DPI English (`en/`) and Chinese (`cn/`) figures.

## Environment Setup
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing Experiments & Figures
1. Place the frozen input datasets (`Four_Regions_A5_Climate_Enhanced_8885.csv` and `Annual_Source_Reclamation_8885.parquet`, built from public V3 mining polygons, GLC_FCS30D, and TerraClimate) in your data directory.
2. Run the 20-seed accelerated Route A/B + CatBoost pipeline:
```bash
python code/run_route_ab_final.py --help
```
3. Regenerate all 5 publication figures directly from frozen summary tables:
```bash
python code/generate_all_figures.py
```

## Hardware Tested
- CPU: Intel Core i5-14600KF (14 cores / 20 threads), 32 GB RAM
- GPU: NVIDIA GeForce RTX 5070 (12 GB VRAM, PyTorch BF16)

## License
Released under the MIT License (see `LICENSE`).
