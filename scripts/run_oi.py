#!/usr/bin/env python3
"""Map SWOT KaRIn Level-3 SLA swaths to daily 00 UTC gridded SSH via multiscale OI.

Stages:
  Step 1: Global coarse-scale SLA background (+/-10 d, 0.25 deg x 0.15 deg superobservations)
  Step 2: Tiled fine-scale SLA increment (+/-3 d, ~6-km superobservations after pass-mean removal)
  Output: Final gridded SSH = SLA_background + SLA_increment + MDT (real SWOT) or training mean SSH (OSSE)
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

from cove3d.swot_oi import (
    BackgroundSeries,
    analyse_background,
    analyse_finescale,
    make_superobs,
    parse_oi_params,
    remove_pass_constant,
)
from cove3d.utils import DAY_S, load_config, read_json, resolve


def iso_day_to_epoch_s(day_iso: str) -> int:
    return int(np.datetime64(day_iso, "D").astype("datetime64[s]").astype(np.int64))


def collect_swath_passes(pass_dir: Path, t0_s: int, window_days: float) -> list[tuple[int, dict[str, np.ndarray]]]:
    """Load pre-extracted per-pass NPZ swaths (lon, lat, time, ssha, area) within the time window."""
    half_win_s = (window_days + 0.5) * DAY_S
    passes: list[tuple[int, dict[str, np.ndarray]]] = []
    for pid, path in enumerate(sorted(pass_dir.glob("*.npz"))):
        with np.load(path) as z:
            t = z["time"].astype(np.float64)
            if t.size == 0 or abs(float(np.median(t)) - t0_s) > half_win_s:
                continue
            v = z["ssha"].astype(np.float64)
            ok = np.isfinite(v)
            if ok.sum() < 100:
                continue
            passes.append(
                (
                    pid,
                    {
                        "lon": z["lon"][ok].astype(np.float64),
                        "lat": z["lat"][ok].astype(np.float64),
                        "time": t[ok],
                        "y": v[ok],
                        "area": z["area"][ok].astype(np.float64),
                    },
                )
            )
    return passes


def build_step1_superobs(passes: list[tuple[int, dict]], t0_s: int, step1_cfg: dict) -> dict[str, np.ndarray]:
    out: dict[str, list[np.ndarray]] = {k: [] for k in ("lon", "lat", "time", "y", "n", "pass_id")}
    win_s = float(step1_cfg["window_days"]) * DAY_S
    for pid, p in passes:
        near = np.abs(p["time"] - t0_s) <= win_s
        if near.sum() < 100:
            continue
        sx, sy, st, sv, sn = make_superobs(
            p["lon"][near],
            p["lat"][near],
            p["time"][near],
            p["y"][near],
            float(step1_cfg["bin_lon_deg"]),
            float(step1_cfg["bin_lat_deg"]),
            p["area"][near],
        )
        for k, val in zip(("lon", "lat", "time", "y", "n"), (sx, sy, st, sv, sn)):
            out[k].append(val)
        out["pass_id"].append(np.full(len(sx), pid, dtype=np.int64))
    return {k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}


def build_step2_superobs(
    passes: list[tuple[int, dict]],
    bg_series: BackgroundSeries,
    t0_s: int,
    step2_params,
) -> dict[str, np.ndarray]:
    out: dict[str, list[np.ndarray]] = {k: [] for k in ("lon", "lat", "time", "d", "n", "pass_id")}
    win_s = step2_params.window_days * DAY_S
    for pid, p in passes:
        near = np.abs(p["time"] - t0_s) <= win_s
        if near.sum() < 100:
            continue
        x, y, t, v, area = (p[k][near] for k in ("lon", "lat", "time", "y", "area"))
        bg_val = bg_series.interpolate_points(t, x, y)
        good = np.isfinite(bg_val)
        if good.sum() < 100:
            continue
        resid, _ = remove_pass_constant((v - bg_val)[good], area[good])
        sx, sy, st, sd, sn = make_superobs(
            x[good], y[good], t[good], resid, step2_params.bin_lon_deg, step2_params.bin_lat_deg, area[good]
        )
        for k, val in zip(("lon", "lat", "time", "d", "n"), (sx, sy, st, sd, sn)):
            out[k].append(val)
        out["pass_id"].append(np.full(len(sx), pid, dtype=np.int64))
    return {k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/config.yaml"))
    parser.add_argument("--mode", choices=("real", "osse"), default="real")
    parser.add_argument("--date", required=True, help="Target map date (YYYY-MM-DD, 00 UTC)")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    oi_cfg = read_json(resolve(cfg, cfg["paths"]["oi_params"]))
    step1_cfg, step2_params = parse_oi_params(oi_cfg)

    out_dir = Path(args.out_dir) if args.out_dir else resolve(cfg, cfg["paths"]["work_dir"]) / f"oi_{args.mode}"
    bg_dir = out_dir / "step1_background"
    bg_dir.mkdir(parents=True, exist_ok=True)

    # Load target grid and mean surface (SWOT L3 MDT for real mode; LLC4320 training mean for OSSE)
    if args.mode == "real":
        with np.load(resolve(cfg, cfg["paths"]["swot_mdt"])) as z:
            lon, lat, mean_ssh = z["lon"], z["lat"], z["mdt"].astype(np.float64)
    else:
        with h5py.File(resolve(cfg, cfg["paths"]["osse_mean_ssh"]), "r") as h:
            lon, lat, mean_ssh = h["longitude"][:], h["latitude"][:], h["m_m"][:].astype(np.float64)
    mask = np.isfinite(mean_ssh)

    pass_dir = resolve(cfg, cfg["paths"]["swot_pass_dir"])
    t0_s = iso_day_to_epoch_s(args.date)

    # Step 1: Daily coarse SLA background over bracketing days [-4, +4] needed by step 2 (+/-3 d)
    for offset in range(-4, 5):
        day_epoch = t0_s + offset * DAY_S
        day_tag = str(np.datetime64(day_epoch, "s").astype("datetime64[D]")).replace("-", "")
        bg_path = bg_dir / f"{day_tag}.npz"
        if bg_path.exists():
            continue
        passes = collect_swath_passes(pass_dir, day_epoch, float(step1_cfg["window_days"]))
        obs1 = build_step1_superobs(passes, day_epoch, step1_cfg)
        sla1, err1, st1 = analyse_background(step1_cfg, lon, lat, mask, day_epoch, obs1)
        np.savez_compressed(bg_path, sla=sla1.astype(np.float32), err=err1.astype(np.float32), stats=json.dumps(st1))

    # Step 2: Fine-scale residual increment and SSH restoration
    bg_series = BackgroundSeries(bg_dir, lon, lat)
    passes_t0 = collect_swath_passes(pass_dir, t0_s, step2_params.window_days)
    obs2 = build_step2_superobs(passes_t0, bg_series, t0_s, step2_params)
    inc, err2, age_h, st2 = analyse_finescale(step2_params, lon, lat, mask, t0_s, obs2)
    sla_bg, err1 = bg_series.day(t0_s)
    ssh_oi = np.where(mask, mean_ssh + sla_bg + inc, np.nan)

    day_tag = args.date.replace("-", "")
    out_path = out_dir / f"{day_tag}.h5"
    with h5py.File(out_path, "w") as h:
        h.create_dataset("lon", data=lon)
        h.create_dataset("lat", data=lat)
        h.create_dataset("ssh_oi", data=ssh_oi.astype(np.float32), compression="lzf")
        h.create_dataset("sla_background", data=sla_bg.astype(np.float32), compression="lzf")
        h.create_dataset("sla_increment", data=inc.astype(np.float32), compression="lzf")
        h.create_dataset("err_frac", data=err2.astype(np.float32), compression="lzf")
        h.create_dataset("err_background", data=err1.astype(np.float32), compression="lzf")
        h.create_dataset("age_h", data=np.where(np.isfinite(age_h), age_h, -1.0).astype(np.float32), compression="lzf")
        h.attrs["date"] = day_tag
        h.attrs["mode"] = args.mode
        h.attrs["step2_stats_json"] = json.dumps(st2)
    print(json.dumps({"date": args.date, "output": str(out_path), "step2": st2}, indent=2))


if __name__ == "__main__":
    main()
