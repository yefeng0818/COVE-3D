"""Surface dynamical diagnostics derived from a single SSH snapshot.

Constructs the seven physical input channels for COVE-3D:
  0: ug_m_s               - surface geostrophic eastward velocity, -(g/f) d(eta)/dy
  1: vg_m_s               - surface geostrophic northward velocity, +(g/f) d(eta)/dx
  2: ssh_hp150_m          - 150-km Gaussian high-pass filtered SSH (eta_hp)
  3: zeta_g_over_f        - normalized geostrophic relative vorticity (zeta_g / f)
  4: strain_g_over_abs_f  - normalized geostrophic strain rate (S_g / |f|)
  5: pressure_curvature   - dimensionless SSH curvature, (2g / f^2) laplacian(eta)
  6: coriolis_over_1e-4   - signed normalized Coriolis parameter (f / 1e-4 s^-1, unstandardized)

Channels 0..5 are derivatives or high-pass anomalies of SSH, making the representation invariant
to additive SSH datum offsets and supporting patch training with single-shot full-domain inference.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from cove3d.utils import (
    CORIOLIS_REF_S,
    EARTH_RADIUS_M,
    GRAVITY_M_S2,
    coriolis_parameter,
    infer_grid_spacing_km,
    rectilinear_coordinates,
)

FEATURE_NAMES = (
    "ug_m_s",
    "vg_m_s",
    "ssh_hp150_m",
    "zeta_g_over_f",
    "strain_g_over_abs_f",
    "pressure_curvature",
    "coriolis_over_1e-4",
)
IN_CHANNELS = 7
NORM_CHANNELS = 6  # channels 0..5 z-scored; channel 6 (f / 1e-4 s^-1) kept physical
HP_FWHM_KM = 150.0


def horizontal_gradients(
    field: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute spherical zonal and meridional gradients (df/dx, df/dy) in SI units."""
    values = np.asarray(field, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("field must be two-dimensional")
    lon_1d, lat_1d = rectilinear_coordinates(lon, lat, values.shape)
    lon_rad = np.deg2rad(lon_1d)
    lat_rad = np.deg2rad(lat_1d)
    df_dy = np.gradient(values, lat_rad, axis=0, edge_order=2) / EARTH_RADIUS_M
    df_dx = np.gradient(values, lon_rad, axis=1, edge_order=2) / (
        EARTH_RADIUS_M * np.cos(lat_rad)[:, None]
    )
    return df_dx, df_dy


def gaussian_lowpass(
    field: np.ndarray,
    *,
    dx_km: float,
    dy_km: float,
    fwhm_km: float = HP_FWHM_KM,
    preserve_missing: bool = True,
    min_weight: float = 0.25,
) -> np.ndarray:
    """Normalized 2-D Gaussian spatial low-pass filter handling NaN masks."""
    values = np.asarray(field, dtype=np.float64)
    sigma_km = fwhm_km / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    sigma = [0.0] * (values.ndim - 2) + [sigma_km / dy_km, sigma_km / dx_km]
    finite = np.isfinite(values)
    num = gaussian_filter(np.where(finite, values, 0.0), sigma=sigma, mode="nearest")
    den = gaussian_filter(finite.astype(np.float64), sigma=sigma, mode="nearest")
    result = np.full_like(values, np.nan, dtype=np.float64)
    valid = den >= min_weight
    result[valid] = num[valid] / den[valid]
    if preserve_missing:
        result[~finite] = np.nan
    return result.astype(np.float32)


def _mask_edges(values: np.ndarray, width: int) -> np.ndarray:
    out = np.asarray(values, dtype=np.float64).copy()
    if width > 0:
        out[:width, :] = np.nan
        out[-width:, :] = np.nan
        out[:, :width] = np.nan
        out[:, -width:] = np.nan
    return out


def compute_ssh_features(
    ssh_m: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    *,
    hp_fwhm_km: float = HP_FWHM_KM,
    min_abs_coriolis_s: float = 1e-5,
    edge_mask_width: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the 7 physical SSH diagnostic channels and their finite-value mask.

    Returns
    -------
    features : np.ndarray, shape (7, H, W), float32
    valid : np.ndarray, shape (H, W), bool
    """
    ssh = np.asarray(ssh_m, dtype=np.float64)
    if ssh.ndim != 2:
        raise ValueError("ssh_m must be a 2-D array (H, W)")

    f = coriolis_parameter(lat, ssh.shape)
    valid_f = np.abs(f) >= min_abs_coriolis_s
    invalid = (~np.isfinite(ssh)) | (~valid_f)

    # First-order geostrophic velocities (u_g, v_g)
    ssh_x, ssh_y = horizontal_gradients(ssh, lon, lat)
    ug = np.full_like(ssh, np.nan)
    vg = np.full_like(ssh, np.nan)
    np.divide(-GRAVITY_M_S2 * ssh_y, f, out=ug, where=valid_f)
    np.divide(GRAVITY_M_S2 * ssh_x, f, out=vg, where=valid_f)
    ug[invalid] = np.nan
    vg[invalid] = np.nan

    # Second-order geostrophic kinematics (vorticity, strain, pressure curvature)
    ug_x, ug_y = horizontal_gradients(ug, lon, lat)
    vg_x, vg_y = horizontal_gradients(vg, lon, lat)
    zeta_g = vg_x - ug_y
    strain_g = np.hypot(ug_x - vg_y, vg_x + ug_y)

    ssh_xx, _ = horizontal_gradients(ssh_x, lon, lat)
    _, ssh_yy = horizontal_gradients(ssh_y, lon, lat)
    laplacian = ssh_xx + ssh_yy

    zeta_over_f = _mask_edges(np.where(invalid, np.nan, zeta_g / f), edge_mask_width)
    strain_over_abs_f = _mask_edges(np.where(invalid, np.nan, strain_g / np.abs(f)), edge_mask_width)
    curvature = _mask_edges(
        np.where(invalid, np.nan, 2.0 * GRAVITY_M_S2 * laplacian / np.square(f)),
        edge_mask_width,
    )

    # 150-km high-pass filtered SSH
    dx_km, dy_km = infer_grid_spacing_km(lon, lat, ssh.shape)
    ssh_lp = gaussian_lowpass(ssh, dx_km=dx_km, dy_km=dy_km, fwhm_km=hp_fwhm_km, preserve_missing=True)
    ssh_hp = ssh - ssh_lp

    f_norm = f / CORIOLIS_REF_S

    features = np.stack(
        (ug, vg, ssh_hp, zeta_over_f, strain_over_abs_f, curvature, f_norm),
        axis=0,
    ).astype(np.float32)
    valid = np.isfinite(features).all(axis=0)
    return features, valid


def normalize_features(
    features: np.ndarray,
    valid: np.ndarray,
    stats: dict,
) -> np.ndarray:
    """Standardize channels 0..5 with training-set moments; preserve channel 6 (f / 1e-4)."""
    out = np.asarray(features, dtype=np.float32).copy()
    mean = np.asarray(stats["inputs"]["mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(stats["inputs"]["std"], dtype=np.float32)[:, None, None]
    out[:NORM_CHANNELS] = (out[:NORM_CHANNELS] - mean) / std
    return np.where(valid[None] & np.isfinite(out), out, 0.0).astype(np.float32)
