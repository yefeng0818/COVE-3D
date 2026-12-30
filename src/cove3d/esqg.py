"""Effective surface-quasigeostrophic (eSQG) physical benchmark.

Implements Klein et al. (2009) and Qiu et al. (2016) with:
  - Spatial mean removed from total SSH (demeaned SSH, preserving the mean ACC jet)
  - 2-D Tukey window (alpha = 0.12)
  - Hard spectral low-pass cutoff removing wavelengths shorter than 20 km
  - LLC4320 hydrographic stratification ratio N0 / |f0| = 21 (20.97) and scaling factor c = 1.0
  - Hemisphere-signed buoyancy relation b_hat = sign(f0) * (N0 k / c) * psi_hat
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.signal.windows import tukey

from cove3d.utils import EARTH_ROTATION_RATE_S, GRAVITY_M_S2, infer_grid_spacing_km


@dataclass(frozen=True)
class ESQGResult:
    u_m_s: np.ndarray
    v_m_s: np.ndarray
    w_m_s: np.ndarray
    streamfunction_m2_s: np.ndarray
    buoyancy_m_s2: np.ndarray
    f0_s: float
    n0_s: float
    n0_over_abs_f0: float
    effective_prandtl_ratio: float


def _nearest_fill(values: np.ndarray) -> np.ndarray:
    field = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(field)
    if not np.any(finite):
        raise ValueError("ssh_m contains no finite values")
    if np.all(finite):
        return field.copy()
    indices = distance_transform_edt(~finite, return_distances=False, return_indices=True)
    return field[tuple(indices)]


def _spectral_filter(
    radial_wavenumber: np.ndarray,
    *,
    minimum_wavelength_km: float | None = 20.0,
    maximum_wavelength_km: float | None = None,
) -> np.ndarray:
    keep = np.ones_like(radial_wavenumber, dtype=bool)
    if minimum_wavelength_km is not None:
        keep &= radial_wavenumber <= 2.0 * np.pi / (minimum_wavelength_km * 1000.0)
    if maximum_wavelength_km is not None:
        keep &= radial_wavenumber >= 2.0 * np.pi / (maximum_wavelength_km * 1000.0)
    keep[0, 0] = False
    return keep.astype(np.float64)


def esqg_inversion(
    ssh_m: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    depth_m: np.ndarray,
    *,
    n0_over_abs_f0: float = 20.97,
    effective_prandtl_ratio: float = 1.0,
    minimum_wavelength_km: float | None = 20.0,
    maximum_wavelength_km: float | None = None,
    taper_fraction: float = 0.12,
) -> ESQGResult:
    """Invert a single gridded SSH snapshot into 3D velocities (u, v, w) via eSQG."""
    ssh = np.asarray(ssh_m, dtype=np.float64)
    depths = np.asarray(depth_m, dtype=np.float64)
    if ssh.ndim != 2:
        raise ValueError("ssh_m must be two-dimensional")
    if depths.ndim != 1 or depths.size == 0 or np.any(depths < 0):
        raise ValueError("depth_m must be a non-empty non-negative 1-D vector")

    filled = _nearest_fill(ssh)
    filled = filled - np.mean(filled)
    ny, nx = filled.shape
    if taper_fraction > 0.0:
        window = tukey(ny, alpha=taper_fraction)[:, None] * tukey(nx, alpha=taper_fraction)[None, :]
        filled = filled * window

    dx_km, dy_km = infer_grid_spacing_km(lon, lat, ssh.shape)
    kx = 2.0 * np.pi * np.fft.rfftfreq(nx, d=dx_km * 1000.0)[None, :]
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy_km * 1000.0)[:, None]
    k_mag = np.hypot(kx, ky)
    scale_filter = _spectral_filter(
        k_mag,
        minimum_wavelength_km=minimum_wavelength_km,
        maximum_wavelength_km=maximum_wavelength_km,
    )

    mean_lat = float(np.mean(np.asarray(lat, dtype=np.float64)))
    f0 = 2.0 * EARTH_ROTATION_RATE_S * np.sin(np.deg2rad(mean_lat))
    if abs(f0) < 1e-5:
        raise ValueError("eSQG inversion is not supported near the equator")
    q = float(n0_over_abs_f0)
    n0 = q * abs(f0)
    c = float(effective_prandtl_ratio)

    # Surface and interior streamfunction
    ssh_hat = np.fft.rfft2(filled) * scale_filter
    psi0_hat = (GRAVITY_M_S2 / f0) * ssh_hat
    z_all = np.r_[0.0, depths][:, None, None]
    decay = np.exp(-q * k_mag[None, :, :] * z_all)
    psi_hat = psi0_hat[None, :, :] * decay

    inv = lambda arr: np.fft.irfft2(arr, s=(ny, nx), axes=(-2, -1))
    psi = inv(psi_hat)
    u = -inv(1j * ky[None, :, :] * psi_hat)
    v = inv(1j * kx[None, :, :] * psi_hat)

    # Buoyancy and horizontal advection J(psi, b) = u db/dx + v db/dy
    b_hat = np.sign(f0) * (n0 * k_mag[None, :, :] / c) * psi_hat
    b_x = inv(1j * kx[None, :, :] * b_hat)
    b_y = inv(1j * ky[None, :, :] * b_hat)
    jac_hat = np.fft.rfft2(u * b_x + v * b_y, axes=(-2, -1)) * scale_filter[None, :, :]

    w_hat = (c ** 2 / n0 ** 2) * (jac_hat[:1] * decay[1:] - jac_hat[1:])
    w = inv(w_hat)

    return ESQGResult(
        u_m_s=u[1:].astype(np.float32),
        v_m_s=v[1:].astype(np.float32),
        w_m_s=w.astype(np.float32),
        streamfunction_m2_s=psi[1:].astype(np.float32),
        buoyancy_m_s2=inv(b_hat[1:]).astype(np.float32),
        f0_s=float(f0),
        n0_s=float(n0),
        n0_over_abs_f0=q,
        effective_prandtl_ratio=c,
    )
