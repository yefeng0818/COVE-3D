#!/usr/bin/env python3
"""Train COVE-3D on complete 48-h low-pass filtered LLC4320 SSH.

Training protocol:
  - 52 training dates (00 UTC every 4 days, 5 Dec 2011 to 26 Jun 2012)
  - 12 random 128x128 patches per date, batch size 4, 6 training ensemble members
  - AdamW (lr = 3e-4, weight decay = 0.01) with linear warmup + cosine decay
  - Validation on gridded simulated SWOT OI maps (10 dates, 20 Jul to 25 Aug 2012)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cove3d.dataset import (
    EtaFrames,
    TruthCropDataset,
    TruthSamples,
    fit_training_statistics,
    load_oi_validation_items,
)
from cove3d.losses import MultiScale3DProbabilisticLoss
from cove3d.metrics import fair_crps_1d
from cove3d.model import COVE3D
from cove3d.utils import interpolate_depth, load_config, read_json, resolve, write_json

REPORT_DEPTH_INDICES = (2, 5, 8, 14)  # 52.7, 229.9, 506.5, 1040.2 m


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def sample_members(
    model: COVE3D,
    x: np.ndarray,
    device: torch.device,
    members: int,
    chunk: int,
) -> np.ndarray:
    xt = torch.from_numpy(x[None]).to(device)
    parts = []
    use_amp = device.type == "cuda"
    for start in range(0, members, chunk):
        n = min(chunk, members - start)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            parts.append(model(xt, num_members=n, stochastic=True)["phys"][0].float().cpu().numpy())
    return np.concatenate(parts, axis=0)


@torch.inference_mode()
def validate(
    model: COVE3D,
    conditions: dict[str, list[dict]],
    targets: dict[str, np.ndarray],
    stats: dict,
    device: torch.device,
    *,
    members: int = 16,
    chunk: int = 4,
    seed: int = 12345,
    select_on: str = "oi",
) -> dict:
    model.eval()
    depth = np.asarray(stats["center_depth_m"], dtype=np.float64)
    grid = np.asarray(stats["primary_nodes_m"], dtype=np.float64)
    dz = np.diff(grid)
    nz = len(depth)
    rstd = np.asarray(stats["target"]["std"], dtype=np.float64)
    sh_std = np.asarray(stats["primary_shear"]["std"], dtype=np.float64).reshape(2, 6).mean(axis=0)

    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(seed)
    if rng_cuda is not None:
        torch.cuda.manual_seed(seed)

    acc: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    try:
        for cond, items in conditions.items():
            for it in items:
                tgt, mask = targets[it["date"]], it["mask"]
                ens = sample_members(model, it["x"], device, members, chunk)
                mean, spread = ens.mean(0), ens.std(0, ddof=1)
                err = mean[:, mask] - tgt[:, mask]

                uv_rmse = np.sqrt(0.5 * (np.mean(err[:nz] ** 2, 1) + np.mean(err[nz : 2 * nz] ** 2, 1)))
                uv_spr = np.sqrt(
                    0.5 * (np.mean(spread[:nz, mask] ** 2, 1) + np.mean(spread[nz : 2 * nz, mask] ** 2, 1))
                )
                wt, wm = tgt[2 * nz :, mask], mean[2 * nz :, mask]
                w_r = np.array(
                    [
                        np.corrcoef(wm[k], wt[k])[0, 1] if wm[k].std() > 0 and wt[k].std() > 0 else 0.0
                        for k in range(nz)
                    ]
                )
                uv_crps = np.array(
                    [fair_crps_1d(ens[:, k, mask][:, ::4], tgt[k, mask][::4]) for k in range(2 * nz)]
                )
                w_crps = np.array(
                    [fair_crps_1d(ens[:, 2 * nz + k, mask][:, ::4], tgt[2 * nz + k, mask][::4]) for k in range(nz)]
                )
                cp = interpolate_depth(mean[: 2 * nz].reshape(2, nz, *mask.shape), depth, grid)
                ct = interpolate_depth(tgt[: 2 * nz].reshape(2, nz, *mask.shape), depth, grid)
                shear = np.sqrt(
                    np.mean(
                        ((-np.diff(cp, axis=1) + np.diff(ct, axis=1)) / dz[None, :, None, None])[:, :, mask] ** 2,
                        axis=(0, 2),
                    )
                )
                for key, val in {
                    "uv_rmse": uv_rmse,
                    "uv_spread": uv_spr,
                    "w_r": np.nan_to_num(w_r),
                    "uv_crps": uv_crps,
                    "w_crps": w_crps,
                    "shear_rmse": shear,
                }.items():
                    acc[f"{cond}|{key}"][it["date"]].append(val)
    finally:
        torch.set_rng_state(rng_cpu)
        if rng_cuda is not None:
            torch.cuda.set_rng_state(rng_cuda, device)

    summary = {k: np.mean([np.mean(v, 0) for v in by_day.values()], 0) for k, by_day in acc.items()}
    out: dict = {}
    for cond in conditions:
        score = (
            0.5 * np.mean(summary[f"{cond}|uv_crps"] / rstd[: 2 * nz])
            + 0.3 * np.mean(summary[f"{cond}|w_crps"] / rstd[2 * nz :])
            + 0.2 * np.mean(summary[f"{cond}|shear_rmse"] / sh_std)
        )
        out[f"{cond}_score"] = round(float(score), 5)
        out[f"{cond}_uv_rmse_cm_s"] = [round(float(summary[f"{cond}|uv_rmse"][i]) * 100.0, 3) for i in REPORT_DEPTH_INDICES]
        out[f"{cond}_w_r"] = [round(float(summary[f"{cond}|w_r"][i]), 3) for i in REPORT_DEPTH_INDICES]
    out["selection_score"] = out[f"{select_on}_score"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/config.yaml"))
    parser.add_argument("--out-dir", default=None, help="Output directory for checkpoints and logs")
    parser.add_argument("--epochs", type=int, default=None, help="Total training epochs")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg["training"]
    mcfg = cfg["model"]
    lcfg = cfg["loss"]

    epochs = int(args.epochs if args.epochs is not None else tcfg["epochs"])
    batch_size = int(args.batch_size if args.batch_size is not None else tcfg["batch_size"])
    out_dir = Path(args.out_dir) if args.out_dir else resolve(cfg, cfg["paths"]["work_dir"]) / "train"
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_all(int(cfg["project"]["seed"]))
    device = torch.device(args.device)

    eta = EtaFrames(resolve(cfg, cfg["paths"]["llc_eta_lp48"]))
    manifest = resolve(cfg, cfg["paths"]["llc_manifest"])
    train_samples = TruthSamples("train", manifest, eta, halo=int(tcfg["crop_halo"]))
    val_samples = TruthSamples("validation", manifest, eta, halo=int(tcfg["crop_halo"]))

    stats_path = out_dir / "normalization.json"
    if stats_path.exists():
        stats = read_json(stats_path)
    else:
        stats = fit_training_statistics(train_samples, stats_path)

    train_samples.attach_normalized(stats)
    val_samples.attach_normalized(stats)
    conditions = {
        "truth": [{"date": it["date"], "x": it["x"], "mask": it["mask"]} for it in val_samples.items],
        "oi": load_oi_validation_items(stats, manifest, dates=val_samples.dates),
    }
    targets = {it["date"]: it["target"] for it in val_samples.items}

    train_ds = TruthCropDataset(
        train_samples,
        crop_size=int(tcfg["crop_size"]),
        halo=int(tcfg["crop_halo"]),
        crops_per_sample=int(tcfg["crops_per_sample"]),
        seed=int(cfg["project"]["seed"]),
    )
    model_kwargs = {
        "in_channels": int(mcfg["in_channels"]),
        "base_channels": int(mcfg["base_channels"]),
        "blocks": tuple(mcfg["blocks"]),
        "basis_rank": int(mcfg["basis_rank"]),
        "drop_path_rate": float(mcfg["drop_path_rate"]),
        "noise_dims": tuple(mcfg["noise_dims"]),
        "spread_head": bool(mcfg["spread_head"]),
    }
    model = COVE3D(
        stats["center_depth_m"], stats["target"]["mean"], stats["target"]["std"], **model_kwargs
    ).to(device)
    criterion = MultiScale3DProbabilisticLoss(
        stats,
        uv_weight=float(lcfg["uv_weight"]),
        w_weight=float(lcfg["w_weight"]),
        multiscale_weight=float(lcfg["multiscale_weight"]),
        grad_es_weight=float(lcfg["grad_es_weight"]),
        shear_weight=float(lcfg["shear_weight"]),
        continuity_weight=float(lcfg["continuity_weight"]),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["learning_rate"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    steps_per_epoch = (len(train_ds) + batch_size - 1) // batch_size
    total_steps = epochs * steps_per_epoch
    warmup = min(150, max(20, total_steps // 15))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return (step_idx + 1) / warmup
        progress = (step_idx - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = bool(tcfg.get("mixed_precision", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    start_epoch, best_score, history = 1, float("inf"), []
    if args.resume and (out_dir / "last.pt").exists():
        ck = torch.load(out_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch = int(ck["epoch"]) + 1
        best_score = float(ck["best_score"])

    for epoch in range(start_epoch, epochs + 1):
        train_ds.set_epoch(epoch)
        model.train()
        t0 = time.perf_counter()
        sums: dict[str, float] = defaultdict(float)
        n_batches = 0
        for batch in DataLoader(train_ds, batch_size=batch_size, shuffle=False, pin_memory=use_amp):
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                out = model(x, num_members=int(tcfg["train_members"]), stochastic=True)
            loss, logs = criterion(out["phys"], y, mask, dx=batch["dx"], dy=batch["dy"])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["grad_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            for k, v in logs.items():
                sums[k] += v
            n_batches += 1

        train_logs = {k: round(v / max(n_batches, 1), 5) for k, v in sums.items()}
        rec = {
            "epoch": epoch,
            "lr": round(float(scheduler.get_last_lr()[0]), 7),
            "train": train_logs,
            "epoch_s": round(time.perf_counter() - t0, 1),
        }

        if epoch % int(tcfg["val_every"]) == 0 or epoch == epochs:
            val = validate(
                model,
                conditions,
                targets,
                stats,
                device,
                members=int(tcfg["val_members"]),
                select_on=str(tcfg["select_on"]),
            )
            rec["val"] = val
            if val["selection_score"] < best_score:
                best_score = val["selection_score"]
                torch.save(
                    {
                        "epoch": epoch,
                        "best_score": best_score,
                        "model": model.state_dict(),
                        "model_cfg": model_kwargs,
                        "statistics": stats,
                        "val": val,
                    },
                    out_dir / "cove3d.pt",
                )

        history.append(rec)
        write_json(out_dir / "history.json", {"best_score": best_score, "history": history})
        torch.save(
            {
                "epoch": epoch,
                "best_score": best_score,
                "model": model.state_dict(),
                "model_cfg": model_kwargs,
                "statistics": stats,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
            },
            out_dir / "last.pt",
        )
        print(f"[Epoch {epoch:03d}/{epochs}] loss={train_logs['total']:.4f} lr={rec['lr']:.2e}", flush=True)


if __name__ == "__main__":
    main()
