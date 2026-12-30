# COVE-3D: Probabilistic Reconstruction of Three-Dimensional Ocean Currents From SWOT Altimetry

Official implementation for:

> Probabilistic Reconstruction of Three-Dimensional Ocean Currents From SWOT Altimetry.

## Overview

This repository implements **COVE-3D** (*Conditional Ocean Velocity Ensemble in 3D*), a physics-informed probabilistic framework for reconstructing upper-ocean three-dimensional (3D) currents and their uncertainties from SWOT sea surface height (SSH) observations.

## Repository Structure

```text
├── configs/
│   ├── config.yaml                  # Model, training, OI, and eSQG configuration
│   ├── normalization.json           # Training normalization statistics
│   └── oi_params.json               # Multiscale OI covariance parameters
├── scripts/
│   ├── train.py                     # Train COVE-3D
│   ├── run_oi.py                    # Multiscale OI mapping for SWOT SSH
│   ├── reconstruct.py               # Reconstruct 3D current ensembles
│   └── evaluate.py                  # Evaluate simulation and glider metrics
├── src/cove3d/
│   ├── model.py                     # COVE-3D probabilistic architecture
│   ├── features.py                  # SSH dynamical diagnostics
│   ├── losses.py                    # Probabilistic and continuity losses
│   ├── dataset.py                   # Training and validation datasets
│   ├── swot_oi.py                   # Multiscale optimal interpolation
│   ├── esqg.py                      # eSQG benchmark
│   ├── metrics.py                   # Evaluation and glider validation metrics
│   └── utils.py                     # Configuration and physical utilities
└── weights/
    └── cove3d.pt                    # Pretrained COVE-3D checkpoint
```

## Data Availability

Raw datasets used in this study are publicly available from their official repositories:

- **MITgcm LLC4320 Hourly Simulation**: Southern Ocean Pre-SWOT LLC4320 archive, NASA PO.DAAC (https://doi.org/10.5067/PRESW-ASJ10)
- **SWOT Level-3 KaRIn SSH**: Low-Rate SSH Expert v3.0, AVISO+/CNES (https://doi.org/10.24400/527896/A01-2023.018)
- **Operational DUACS Level-4 SSH** (independent comparison): $0.125^\circ$ daily product (`SEALEVEL_GLO_PHY_L4_MY_008_047`), Copernicus Marine Service (https://doi.org/10.48670/moi-00148)
- **Seaglider SG681 Observations (FOCUS Campaign)**: Hydrographic profiles and depth-averaged currents, Zenodo (https://doi.org/10.5281/zenodo.17252347)

## Usage

```bash
pip install -r requirements.txt
pip install -e .

# 1. Train COVE-3D on filtered LLC4320 SSH
python scripts/train.py --config configs/config.yaml

# 2. Map SWOT Level-3 SLA swaths to daily 00 UTC gridded SSH via multiscale OI
python scripts/run_oi.py --config configs/config.yaml --mode real --date 2024-01-15

# 3. Reconstruct 32-member 3D ocean current ensembles (+ optional eSQG benchmark)
python scripts/reconstruct.py \
    --config configs/config.yaml \
    --checkpoint weights/cove3d.pt \
    --input data/real_oi/20240115.h5 \
    --output outputs/reconstructions/cove3d_20240115.h5 \
    --members 32 --run-esqg

# 4. Evaluate LLC4320/OSSE 3D skill, KE spectra, ensemble calibration, or SG681 glider matchups
python scripts/evaluate.py --config configs/config.yaml --mode llc --pred-dir outputs/reconstructions
```
