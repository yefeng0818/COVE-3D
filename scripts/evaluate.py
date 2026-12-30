#!/usr/bin/env python3
"""Evaluate COVE-3D reconstructions on LLC4320/OSSE benchmarks or Seaglider SG681 observations.

Supports:
  --mode llc    : Depth-dependent r, RMSE, NRMSE, 500-m horizontal KE spectra, and ensemble
                  uncertainty calibration (fair CRPS, spread-error, 90% PI coverage) across
                  interior-box LLC4320 / OSSE test fields.
  --mode glider : Independent validation against FOCUS Seaglider SG681 depth-averaged currents
                  (DAC) and cross-track thermal-wind shear profiles Delta u_n relative to 900 m.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cove3d.metrics import (
    empirical_coverage,
    evaluate_glider_shear,
    fair_crps_1d,
    isotropic_ke_spectrum,
    spread_error_bins,
    stats_per_level,
)
from cove3d.utils import load_config


def evaluate_llc_dir(pred_dir: Path, cfg: dict) -> dict:
    """Summarize depth-resolved velocity skill and 500-m KE spectra across saved test HDF5 files."""
    lon_min, lon_max = cfg["domain"]["interior_box_lon_deg"]
    lat_min, lat_max = cfg["domain"]["interior_box_lat_deg"]

    files = sorted(pred_dir.glob("*.h5"))
    if not files:
        raise FileNotFoundError(f"No HDF5 reconstruction files found in {pred_dir}")

    per_day_stats = {"u": [], "v": [], "w": []}
    ke_ratio_50km = []
    w507_cov90 = []
    w507_spread, w507_err = [], []
    depth_m = None

    for fp in files:
        with h5py.File(fp, "r") as h:
            lon, lat = h["lon"][:], h["lat"][:]
            depth_m = h["depth_m"][:]
            pred = h["cove3d_mean"][:].astype(np.float64)
            truth = h["truth"][:].astype(np.float64)
            valid = h["valid"][:].astype(bool)

            in_lon = (lon >= lon_min) & (lon <= lon_max)
            in_lat = (lat >= lat_min) & (lat <= lat_max)
            box = valid & (in_lat[:, None] & in_lon[None, :])

            nz = len(depth_m)
            for comp, sl in (("u", slice(0, nz)), ("v", slice(nz, 2 * nz)), ("w", slice(2 * nz, 3 * nz))):
                per_day_stats[comp].append(stats_per_level(pred[sl, box], truth[sl, box]))

            # 500-m (level index 8: 506.5 m) isotropic horizontal KE spectrum in the interior box
            k_cpkm, psd_pred = isotropic_ke_spectrum(
                pred[8][np.ix_(in_lat, in_lon)], pred[nz + 8][np.ix_(in_lat, in_lon)], lon[in_lon], lat[in_lat]
            )
            _, psd_true = isotropic_ke_spectrum(
                truth[8][np.ix_(in_lat, in_lon)], truth[nz + 8][np.ix_(in_lat, in_lon)], lon[in_lon], lat[in_lat]
            )
            j50 = int(np.argmin(np.abs(1.0 / np.maximum(k_cpkm, 1e-6) - 50.0)))
            if np.isfinite(psd_pred[j50]) and psd_true[j50] > 0:
                ke_ratio_50km.append(float(psd_pred[j50] / psd_true[j50]))

            if "cove3d_members" in h:
                ens_w507 = h["cove3d_members"][:, 2 * nz + 8, box] * 86_400.0
                tgt_w507 = truth[2 * nz + 8, box] * 86_400.0
                w507_cov90.append(empirical_coverage(ens_w507, tgt_w507, alpha=0.90))
                w507_spread.append(ens_w507.std(axis=0, ddof=1))
                w507_err.append(ens_w507.mean(axis=0) - tgt_w507)

    summary: dict = {
        "n_files": len(files),
        "depth_m": depth_m.tolist(),
        "ke_500m_ratio_near_50km": round(float(np.mean(ke_ratio_50km)), 3) if ke_ratio_50km else None,
    }
    for comp, factor in (("u", 100.0), ("v", 100.0), ("w", 86_400.0)):
        mean_arr = np.nanmean(per_day_stats[comp], axis=0)
        summary[comp] = {
            "r": np.round(mean_arr[:, 0], 4).tolist(),
            "rmse": np.round(mean_arr[:, 1] * factor, 3).tolist(),
            "relative_rmse": np.round(mean_arr[:, 2], 4).tolist(),
            "sd_ratio": np.round(mean_arr[:, 3], 4).tolist(),
        }
    if w507_cov90:
        ss = spread_error_bins(np.concatenate(w507_spread), np.concatenate(w507_err), nbins=8)
        summary["w507_uncertainty"] = {
            "coverage_90": round(float(np.mean(w507_cov90)), 4),
            "rms_spread_m_d": round(float(ss["rms_spread"]), 2),
            "rmse_m_d": round(float(ss["rmse"]), 2),
        }
    return summary


def evaluate_glider_archive(glider_npz: Path) -> dict:
    """Evaluate matched Seaglider SG681 DAC and cross-track thermal-wind shear archives."""
    with np.load(glider_npz, allow_pickle=False) as z:
        obs_dac = z["obs_dac"].astype(np.float64)        # (N, 2) cm s^-1
        rec_dac = z["rec_dac"].astype(np.float64)        # (N, 2) cm s^-1
        out: dict = {
            "n_dives": int(len(obs_dac)),
            "dac_rmse_cm_s": {
                "east": round(float(np.sqrt(np.mean((rec_dac[:, 0] - obs_dac[:, 0]) ** 2))), 2),
                "north": round(float(np.sqrt(np.mean((rec_dac[:, 1] - obs_dac[:, 1]) ** 2))), 2),
            },
            "dac_corr": {
                "east": round(float(np.corrcoef(rec_dac[:, 0], obs_dac[:, 0])[0, 1]), 3),
                "north": round(float(np.corrcoef(rec_dac[:, 1], obs_dac[:, 1])[0, 1]), 3),
            },
        }
        if "rec_dac_members" in z:
            mem = z["rec_dac_members"].astype(np.float64)  # (N, M, 2)
            out["dac_uncertainty"] = {
                "crps_east_cm_s": round(fair_crps_1d(mem[:, :, 0].T, obs_dac[:, 0]), 2),
                "crps_north_cm_s": round(fair_crps_1d(mem[:, :, 1].T, obs_dac[:, 1]), 2),
                "coverage_90_east": round(empirical_coverage(mem[:, :, 0].T, obs_dac[:, 0], alpha=0.90), 3),
                "coverage_90_north": round(empirical_coverage(mem[:, :, 1].T, obs_dac[:, 1], alpha=0.90), 3),
            }
        if "obs_u_cross" in z and "rec_u_cross" in z:
            shear = evaluate_glider_shear(z["rec_u_cross"].astype(np.float64), z["obs_u_cross"].astype(np.float64))
            out["vertical_shear_rel900"] = {
                "r": np.round(shear["shear_r"], 3).tolist(),
                "amplitude_ratio": np.round(shear["amplitude_ratio"], 3).tolist(),
                "rmse_cm_s": np.round(shear["shear_rmse"], 2).tolist(),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/config.yaml"))
    parser.add_argument("--mode", choices=("llc", "glider"), required=True)
    parser.add_argument("--pred-dir", type=Path, help="Directory of reconstructed LLC4320/OSSE HDF5 files")
    parser.add_argument("--glider-npz", type=Path, help="Matched Seaglider SG681 archive (.npz)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.mode == "llc":
        if not args.pred_dir:
            raise SystemExit("--pred-dir is required for --mode llc")
        result = evaluate_llc_dir(args.pred_dir, cfg)
    else:
        if not args.glider_npz:
            raise SystemExit("--glider-npz is required for --mode glider")
        result = evaluate_glider_archive(args.glider_npz)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
