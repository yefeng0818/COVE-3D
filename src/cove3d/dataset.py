"""LLC4320 training samples, 128x128 random patch dataset, and OSSE OI validation loader.

Training setup:
  - Inputs: 52 complete 48-h Lanczos low-pass filtered LLC4320 SSH maps at 00 UTC
    (every 4 days from 5 December 2011 to 26 June 2012), converted into 7 physical channels.
  - Targets: 48-h low-pass filtered 3D velocities (u, v, w) at 15 depth levels (0.5-1,040.2 m),
    with w additionally smoothed by a 20-km Butterworth spatial low-pass filter.
  - Patches: 12 random 128x128 crops per training date with an 8-pixel loss halo.
  - Validation: gridded simulated SWOT OI SSH maps on 10 dates (20 July to 25 August 2012).
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.ndimage import binary_erosion
from torch.utils.data import Dataset

from cove3d.features import FEATURE_NAMES, HP_FWHM_KM, NORM_CHANNELS, compute_ssh_features, normalize_features
from cove3d.utils import grid_metrics_m, interpolate_depth, primary_depth_nodes, read_json, write_json


def date_to_epoch_s(date_yyyymmdd: str) -> int:
    iso = f"{date_yyyymmdd[:4]}-{date_yyyymmdd[4:6]}-{date_yyyymmdd[6:]}T00:00:00"
    return int(np.datetime64(iso).astype("datetime64[s]").astype(np.int64))


class EtaFrames:
    """Reader for 00 UTC frames of 48-h Lanczos low-pass filtered LLC4320 SSH."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        with h5py.File(self.path, "r") as h:
            self.time = h["time_epoch_s"][:]
            self.lon = h["lon"][:]
            self.lat = h["lat"][:]
        self.index = {int(t): i for i, t in enumerate(self.time)}

    def get(self, date_yyyymmdd: str) -> np.ndarray:
        idx = self.index.get(date_to_epoch_s(date_yyyymmdd))
        if idx is None:
            raise KeyError(f"{date_yyyymmdd} 00 UTC not found in {self.path}")
        with h5py.File(self.path, "r") as h:
            return np.asarray(h["eta_lp_m"][idx], dtype=np.float64)


def manifest_records(manifest_path: str | Path, split: str) -> list[dict]:
    manifest = read_json(manifest_path)
    rows = sorted(
        (r for r in manifest["records"] if r["split"] == split),
        key=lambda r: (r["date"], r.get("event_id", "")),
    )
    if not rows:
        raise ValueError(f"No records for split={split!r} in {manifest_path}")
    return rows


def unique_date_records(rows: list[dict]) -> dict[str, dict]:
    by_date: dict[str, dict] = {}
    for row in rows:
        by_date.setdefault(row["date"], row)
    return by_date


def build_training_mask(valid: np.ndarray, target: np.ndarray, halo: int = 8) -> np.ndarray:
    eroded = binary_erosion(valid, iterations=2, border_value=0)
    interior = np.zeros_like(eroded)
    interior[halo:-halo, halo:-halo] = True
    return eroded & interior & np.isfinite(target).all(axis=0)


class TruthSamples:
    """In-memory collection of complete LLC4320 SSH features, masks, and 3D velocity targets."""

    def __init__(
        self,
        split: str,
        manifest_path: str | Path,
        eta_frames: EtaFrames,
        *,
        halo: int = 8,
    ) -> None:
        self.lon = eta_frames.lon
        self.lat = eta_frames.lat
        self.dx_m, self.dy_m = grid_metrics_m(self.lon, self.lat)
        sample_dir = Path(manifest_path).parent
        by_date = unique_date_records(manifest_records(manifest_path, split))
        self.dates = sorted(by_date)
        self.items: list[dict] = []

        for day in self.dates:
            with h5py.File(sample_dir / by_date[day]["output"], "r") as h:
                target = np.asarray(h["targets_m_s"], dtype=np.float32)
                self.depth_m = np.asarray(h["center_depth_m"], dtype=np.float64)
            feats, valid = compute_ssh_features(eta_frames.get(day), self.lon, self.lat)
            mask = build_training_mask(valid, target, halo=halo)
            self.items.append({"date": day, "feats": feats, "valid": valid, "mask": mask, "target": target})

    def attach_normalized(self, stats: dict) -> None:
        for item in self.items:
            item["x"] = normalize_features(item["feats"], item["valid"], stats)


def fit_training_statistics(
    train: TruthSamples,
    output_path: str | Path | None = None,
    *,
    uv_floor: float = 1e-3,
    w_floor: float = 1e-7,
    shear_floor: float = 1e-6,
) -> dict:
    """Compute training-only feature, velocity target, and vertical-shear moments (date-equal)."""
    depth = np.asarray(train.depth_m, dtype=np.float64)
    grid = primary_depth_nodes(depth)
    dz_nodes = np.diff(grid)

    f_mom, t_mom, s_mom = [], [], []
    for item in train.items:
        mask = item["mask"]
        f_vals = item["feats"][:NORM_CHANNELS, mask].astype(np.float64)
        f_mom.append(np.stack((f_vals.mean(1), np.square(f_vals).mean(1))))

        t_vals = item["target"][:, mask].astype(np.float64)
        t_mom.append(np.stack((t_vals.mean(1), np.square(t_vals).mean(1))))

        coarse = interpolate_depth(
            item["target"][:30].reshape(2, len(depth), *mask.shape).astype(np.float64), depth, grid
        )
        shear = (-np.diff(coarse, axis=1) / dz_nodes[None, :, None, None]).reshape(12, -1)[:, mask.ravel()]
        s_mom.append(np.stack((shear.mean(1), np.square(shear).mean(1))))

    def finalize(per_date: list[np.ndarray], floor: np.ndarray) -> dict:
        mean, second = np.mean(per_date, axis=0)
        raw = np.sqrt(np.maximum(second - mean ** 2, 0.0))
        return {"mean": mean.tolist(), "std": np.maximum(raw, floor).tolist()}

    f_mean, f_second = np.mean(f_mom, axis=0)
    f_std = np.sqrt(np.maximum(f_second - f_mean ** 2, 1e-12))

    stats = {
        "schema": "cove3d_training_statistics_v1",
        "feature_names": list(FEATURE_NAMES),
        "hp_fwhm_km": HP_FWHM_KM,
        "center_depth_m": depth.tolist(),
        "primary_nodes_m": grid.tolist(),
        "inputs": {"mean": f_mean.tolist(), "std": f_std.tolist()},
        "target": finalize(t_mom, np.r_[np.full(30, uv_floor), np.full(15, w_floor)]),
        "primary_shear": finalize(s_mom, np.full(12, shear_floor)),
        "train_dates": train.dates,
        "validation_or_evaluation_used": False,
    }
    if output_path is not None:
        write_json(output_path, stats)
    return stats


def load_oi_validation_items(
    stats: dict,
    manifest_path: str | Path,
    dates: list[str] | None = None,
) -> list[dict]:
    """Load gridded simulated SWOT OI validation maps for checkpoint selection."""
    sample_dir = Path(manifest_path).parent
    items: list[dict] = []
    for row in manifest_records(manifest_path, "validation"):
        if dates is not None and row["date"] not in dates:
            continue
        with h5py.File(sample_dir / row["output"], "r") as h:
            lon, lat = h["longitude"][:], h["latitude"][:]
            ssh = np.asarray(h["ssh/bs"], dtype=np.float64)
            loss_mask = np.asarray(h["loss_mask"], dtype=bool)
        feats, valid = compute_ssh_features(ssh, lon, lat)
        items.append(
            {
                "date": row["date"],
                "sample_id": row.get("sample_id", row["date"]),
                "x": normalize_features(feats, valid, stats),
                "mask": loss_mask & valid,
            }
        )
    return items


class TruthCropDataset(Dataset):
    """Random 128x128 crop dataset (8-pixel halo, >=40% supervised interior)."""

    def __init__(
        self,
        samples: TruthSamples,
        *,
        crop_size: int = 128,
        halo: int = 8,
        crops_per_sample: int = 12,
        seed: int = 20261126,
    ) -> None:
        self.samples = samples
        self.crop_size = int(crop_size)
        self.halo = int(halo)
        self.crops_per_sample = int(crops_per_sample)
        self.seed = int(seed)

        self.eligible: list[list[tuple[int, int]]] = []
        for item in samples.items:
            mask = item["mask"]
            ny, nx = mask.shape
            integral = np.pad(mask.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
            yy, xx = np.meshgrid(
                np.arange(0, ny - self.crop_size + 1, 4),
                np.arange(0, nx - self.crop_size + 1, 4),
                indexing="ij",
            )
            a, b = yy + self.halo, xx + self.halo
            c, d = yy + self.crop_size - self.halo, xx + self.crop_size - self.halo
            cnt = integral[c, d] - integral[a, d] - integral[c, b] + integral[a, b]
            keep = cnt >= int(0.40 * (self.crop_size - 2 * self.halo) ** 2)
            pts = list(zip(yy[keep].tolist(), xx[keep].tolist()))
            if not pts:
                raise ValueError(f"No eligible crops found for date {item['date']}")
            self.eligible.append(pts)
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(epoch)]))
        stream: list[tuple[int, int, int]] = []
        for idx in rng.permutation(len(self.samples.items)):
            pts = self.eligible[int(idx)]
            for _ in range(self.crops_per_sample):
                y0, x0 = pts[int(rng.integers(len(pts)))]
                stream.append((int(idx), y0, x0))
        rng.shuffle(stream)
        self.stream = stream

    def __len__(self) -> int:
        return len(self.stream)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        idx, y0, x0 = self.stream[index]
        item = self.samples.items[idx]
        cs = self.crop_size
        win = (slice(y0, y0 + cs), slice(x0, x0 + cs))
        mask = item["mask"][win].copy()
        if self.halo > 0:
            mask[: self.halo] = False
            mask[-self.halo :] = False
            mask[:, : self.halo] = False
            mask[:, -self.halo :] = False
        y = np.where(mask[None], item["target"][(slice(None),) + win], 0.0).astype(np.float32)
        return {
            "x": torch.from_numpy(item["x"][(slice(None),) + win].copy()),
            "y": torch.from_numpy(y),
            "mask": torch.from_numpy(mask),
            "dx": torch.from_numpy(self.samples.dx_m[y0 : y0 + cs].copy()),
            "dy": torch.from_numpy(self.samples.dy_m[y0 : y0 + cs].copy()),
        }
