#!/usr/bin/env python3
"""Reconstruct 3D ocean current ensembles (0.5-1,040 m) from a gridded SSH map using COVE-3D.

Uses the pretrained checkpoint (weights/cove3d.pt) to generate 32 single-step ensemble members
of (u, v, w) across 15 vertical levels, with optional paired eSQG benchmark output.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.ndimage import binary_erosion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cove3d.esqg import esqg_inversion
from cove3d.model import load_cove3d, predict_ensemble
from cove3d.utils import load_config, read_json, resolve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/config.yaml"))
    parser.add_argument("--checkpoint", default=None, help="Path to COVE-3D checkpoint (default: weights/cove3d.pt)")
    parser.add_argument("--input", required=True, help="Input HDF5 file containing lon, lat, and SSH dataset")
    parser.add_argument("--ssh-key", default="ssh_oi", help="Dataset name for gridded SSH (m) in input HDF5")
    parser.add_argument("--output", required=True, help="Output HDF5 path for reconstructed 3D currents")
    parser.add_argument("--members", type=int, default=None, help="Number of ensemble members (default: 32)")
    parser.add_argument("--chunk", type=int, default=None, help="Members decoded per forward pass (default: 4)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--save-members", action="store_true", help="Also store all individual ensemble members")
    parser.add_argument("--run-esqg", action="store_true", help="Also compute paired eSQG (N0/|f0|=21, c=1.0) benchmark")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = load_config(args.config)
    icfg = cfg["inference"]
    ckpt_path = Path(args.checkpoint) if args.checkpoint else resolve(cfg, cfg["paths"]["checkpoint"])
    norm_stats = read_json(resolve(cfg, cfg["paths"]["normalization"]))

    members = int(args.members if args.members is not None else icfg["members"])
    chunk = int(args.chunk if args.chunk is not None else icfg["member_chunk"])
    seed = int(args.seed if args.seed is not None else icfg["seed"])

    t0 = time.perf_counter()
    model, stats = load_cove3d(ckpt_path, device=args.device, stats=norm_stats)
    depth_m = np.asarray(stats["center_depth_m"], dtype=np.float32)

    with h5py.File(args.input, "r") as h:
        lon = h["lon"][:].astype(np.float64)
        lat = h["lat"][:].astype(np.float64)
        ssh = h[args.ssh_key][:].astype(np.float64)

    ens, valid = predict_ensemble(model, stats, ssh, lon, lat, members=members, chunk=chunk, seed=seed)
    valid = binary_erosion(valid, iterations=2, border_value=0)
    ens[:, :, ~valid] = np.nan

    ens_mean = ens.mean(axis=0).astype(np.float32)
    ens_std = ens.std(axis=0, ddof=1).astype(np.float32) if members > 1 else np.zeros_like(ens_mean)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as h:
        h.attrs["checkpoint"] = ckpt_path.name
        h.attrs["members"] = members
        h.attrs["seed"] = seed
        h.attrs["channel_order"] = "u(15), v(15), w(15) in m s^-1"
        h.create_dataset("lon", data=lon)
        h.create_dataset("lat", data=lat)
        h.create_dataset("depth_m", data=depth_m)
        h.create_dataset("ssh_m", data=ssh.astype(np.float32), compression="lzf")
        h.create_dataset("valid", data=valid, compression="lzf")
        h.create_dataset("cove3d_mean", data=ens_mean, compression="lzf")
        h.create_dataset("cove3d_std", data=ens_std, compression="lzf")
        if args.save_members:
            h.create_dataset("cove3d_members", data=ens.astype(np.float32), compression="lzf")

        if args.run_esqg:
            ecfg = cfg["esqg"]
            esqg = esqg_inversion(
                ssh,
                lon,
                lat,
                depth_m,
                n0_over_abs_f0=float(ecfg["n0_over_abs_f0"]),
                effective_prandtl_ratio=float(ecfg["effective_prandtl_ratio"]),
                minimum_wavelength_km=ecfg["minimum_wavelength_km"],
                maximum_wavelength_km=ecfg["maximum_wavelength_km"],
                taper_fraction=float(ecfg["taper_fraction"]),
            )
            esqg_uvw = np.concatenate((esqg.u_m_s, esqg.v_m_s, esqg.w_m_s), axis=0)
            esqg_uvw[:, ~valid] = np.nan
            h.create_dataset("esqg_uvw", data=esqg_uvw.astype(np.float32), compression="lzf")
            h.attrs["esqg_n0_over_abs_f0"] = esqg.n0_over_abs_f0

    print(
        json.dumps(
            {
                "input": str(args.input),
                "output": str(out_path),
                "members": members,
                "valid_pixels": int(valid.sum()),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
