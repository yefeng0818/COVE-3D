"""Configuration loader, physical constants, grid metrics, and depth utilities."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

EARTH_RADIUS_M = 6_371_000.0
EARTH_RADIUS_KM = 6_371.0
EARTH_ROTATION_RATE_S = 7.2921159e-5
GRAVITY_M_S2 = 9.80665
CORIOLIS_REF_S = 1.0e-4
DAY_S = 86_400

PRIMARY_SHEAR_NODES_M = np.asarray(
    [50.0, 99.37, 154.99, 229.855, 299.505, 410.41, 500.0],
    dtype=np.float64,
)


# ----------------------------------------------------------------------------- configuration & JSON
def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML configuration and attach repository root."""
    cfg_path = Path(path).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    root = Path(cfg.get("project", {}).get("root", cfg_path.parents[1]))
    cfg["_root"] = str(root if root.is_absolute() else (cfg_path.parent / root).resolve())
    cfg["_config_path"] = str(cfg_path)
    return cfg


def resolve(cfg: dict[str, Any], value: str | Path) -> Path:
    """Resolve a path relative to the repository root in ``cfg``."""
    p = Path(value)
    return p if p.is_absolute() else Path(cfg["_root"]) / p


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, target)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ----------------------------------------------------------------------------- depth utilities
def primary_depth_nodes(depth_m: np.ndarray) -> np.ndarray:
    """Return the seven primary depth nodes (50-500 m) used for vertical-shear supervision."""
    depth = np.asarray(depth_m, dtype=np.float64)
    if depth[0] > PRIMARY_SHEAR_NODES_M[0] or depth[-1] < PRIMARY_SHEAR_NODES_M[-1]:
        raise ValueError("Depth vector must span [50, 500] m for primary shear nodes")
    return PRIMARY_SHEAR_NODES_M.copy()


def interpolate_depth(value: np.ndarray | torch.Tensor, depth_m: np.ndarray, target_depths_m: np.ndarray):
    """Linearly interpolate a field along depth axis -3 onto ``target_depths_m``."""
    depth = np.asarray(depth_m, dtype=np.float64)
    parts = []
    for z in np.asarray(target_depths_m, dtype=np.float64):
        exact = np.flatnonzero(np.isclose(depth, z, rtol=0.0, atol=1e-3))
        if len(exact):
            parts.append(value[..., int(exact[0]), :, :])
            continue
        hi = int(np.searchsorted(depth, z))
        lo = hi - 1
        if lo < 0 or hi >= len(depth):
            raise ValueError(f"Requested depth {z} m lies outside [{depth[0]}, {depth[-1]}] m")
        alpha = float((z - depth[lo]) / (depth[hi] - depth[lo]))
        parts.append(value[..., lo, :, :] * (1.0 - alpha) + value[..., hi, :, :] * alpha)
    return torch.stack(parts, dim=-3) if torch.is_tensor(value) else np.stack(parts, axis=-3)


def depth_weights(depth_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized node-thickness weights and interval-thickness weights."""
    depth = np.asarray(depth_m, dtype=np.float64)
    delta = np.diff(depth)
    if np.any(delta <= 0):
        raise ValueError("Depth levels must be strictly increasing")
    node_dz = np.r_[delta[0] / 2.0, (delta[:-1] + delta[1:]) / 2.0, delta[-1] / 2.0]
    return node_dz / node_dz.sum(), delta / delta.sum()


# ----------------------------------------------------------------------------- rectilinear grid geometry
def rectilinear_coordinates(
    lon: np.ndarray,
    lat: np.ndarray,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and return 1-D monotonically increasing (lon, lat) coordinates."""
    lon_arr = np.asarray(lon, dtype=np.float64)
    lat_arr = np.asarray(lat, dtype=np.float64)
    if lon_arr.ndim == 2:
        lon_arr = lon_arr[0, :]
    if lat_arr.ndim == 2:
        lat_arr = lat_arr[:, 0]
    if lon_arr.ndim != 1 or len(lon_arr) != shape[1]:
        raise ValueError("Longitude must be a 1-D x coordinate or rectilinear 2-D grid")
    if lat_arr.ndim != 1 or len(lat_arr) != shape[0]:
        raise ValueError("Latitude must be a 1-D y coordinate or rectilinear 2-D grid")
    if np.any(np.diff(lon_arr) <= 0) or np.any(np.diff(lat_arr) <= 0):
        raise ValueError("Longitude and latitude must increase monotonically")
    return lon_arr, lat_arr


def infer_grid_spacing_km(
    lon: np.ndarray,
    lat: np.ndarray,
    shape: tuple[int, int] | None = None,
) -> tuple[float, float]:
    """Return characteristic zonal and meridional grid spacing (dx_km, dy_km)."""
    if shape is None:
        lon_arr, lat_arr = np.asarray(lon), np.asarray(lat)
        shape = (len(lat_arr), len(lon_arr)) if lon_arr.ndim == 1 else lon_arr.shape
    lon_1d, lat_1d = rectilinear_coordinates(lon, lat, shape)
    mean_lat_rad = np.deg2rad(float(np.nanmean(lat_1d)))
    dx_km = EARTH_RADIUS_M * np.cos(mean_lat_rad) * np.deg2rad(np.median(np.diff(lon_1d))) / 1000.0
    dy_km = EARTH_RADIUS_M * np.deg2rad(np.median(np.diff(lat_1d))) / 1000.0
    return float(dx_km), float(dy_km)


def grid_metrics_m(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-row forward-difference grid spacings (dx_m, dy_m) in metres."""
    lon_1d = np.asarray(lon, dtype=np.float64)
    lat_1d = np.asarray(lat, dtype=np.float64)
    if lon_1d.ndim == 2:
        lon_1d = lon_1d[0, :]
    if lat_1d.ndim == 2:
        lat_1d = lat_1d[:, 0]
    dlon = np.deg2rad(float(np.median(np.diff(lon_1d))))
    dx = EARTH_RADIUS_M * np.cos(np.deg2rad(lat_1d)) * dlon
    dlat = np.deg2rad(np.diff(lat_1d))
    dy = EARTH_RADIUS_M * np.r_[dlat, dlat[-1]]
    return dx.astype(np.float32), dy.astype(np.float32)


def coriolis_parameter(lat: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Return signed Coriolis parameter f (s^-1) on a 2-D rectilinear grid."""
    dummy_lon = np.arange(shape[1], dtype=np.float64)
    _, lat_1d = rectilinear_coordinates(dummy_lon, lat, shape)
    f_1d = 2.0 * EARTH_ROTATION_RATE_S * np.sin(np.deg2rad(lat_1d))
    return np.broadcast_to(f_1d[:, None], shape).astype(np.float64)
