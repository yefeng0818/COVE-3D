"""Evaluation metrics for LLC4320/OSSE benchmarks, uncertainty calibration, and SG681 glider validation.

Implements:
  - Per-depth correlation r, RMSE, relative RMSE (NRMSE), and spatial SD ratio
  - Isotropic 2-D horizontal kinetic energy (KE) wavenumber spectrum (500 m)
  - Unbiased fair CRPS, spread-error binning, and empirical 90% prediction-interval coverage
  - Vorticity-strain conditional mean vertical velocity and 3D continuity diagnostics
  - Seaglider SG681 depth-averaged current (DAC) and cross-track thermal-wind shear Delta u_n
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal.windows import hann

from cove3d.utils import EARTH_RADIUS_KM, EARTH_ROTATION_RATE_S, infer_grid_spacing_km


# ----------------------------------------------------------------------------- deterministic & spectral skill
def stats_per_level(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Compute per-depth [r, RMSE, relative_RMSE, SD_ratio] for (nz, N) arrays."""
    nz = pred.shape[0]
    out = np.full((nz, 4), np.nan, dtype=np.float64)
    for k in range(nz):
        a, b = pred[k], truth[k]
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        if a.size > 10 and b.std() > 0 and a.std() > 0:
            rmse = float(np.sqrt(np.mean((a - b) ** 2)))
            rms_b = float(np.sqrt(np.mean(b ** 2)))
            out[k] = (
                float(np.corrcoef(a, b)[0, 1]),
                rmse,
                rmse / max(rms_b, 1e-12),
                float(a.std() / b.std()),
            )
    return out


def isotropic_ke_spectrum(
    u: np.ndarray,
    v: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    *,
    nbins: int = 40,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute azimuthally averaged 1-D isotropic horizontal KE power spectral density.

    Returns
    -------
    k_cpkm : np.ndarray
        Bin-center radial wavenumber (cycles km^-1).
    psd_ke : np.ndarray
        Horizontal KE spectral density (m^2 s^-2 / (cycles km^-1)).
    """
    u64 = np.asarray(u, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    ny, nx = u64.shape
    dx_km, dy_km = infer_grid_spacing_km(lon, lat, (ny, nx))

    win = hann(ny)[:, None] * hann(nx)[None, :]
    norm = np.sum(win ** 2)
    u_hat = np.fft.fft2((u64 - np.nanmean(u64)) * win)
    v_hat = np.fft.fft2((v64 - np.nanmean(v64)) * win)
    psd2d = 0.5 * (np.abs(u_hat) ** 2 + np.abs(v_hat) ** 2) * (dx_km * dy_km) / norm

    kx = np.fft.fftfreq(nx, d=dx_km)[None, :]
    ky = np.fft.fftfreq(ny, d=dy_km)[:, None]
    kr = np.hypot(kx, ky)
    k_max = min(0.5 / dx_km, 0.5 / dy_km)
    edges = np.linspace(0.0, k_max, nbins + 1)
    k_mid = 0.5 * (edges[:-1] + edges[1:])

    psd1d = np.full(nbins, np.nan, dtype=np.float64)
    for b in range(nbins):
        sel = (kr >= edges[b]) & (kr < edges[b + 1])
        if np.any(sel):
            psd1d[b] = float(np.mean(psd2d[sel]) * 2.0 * np.pi * k_mid[b])
    return k_mid, psd1d


# ----------------------------------------------------------------------------- probabilistic metrics
def fair_crps_1d(ensemble: np.ndarray, truth: np.ndarray) -> float:
    """Exact unbiased fair CRPS for ensemble (M, N) and target truth (N,)."""
    m_size = ensemble.shape[0]
    term1 = np.mean(np.abs(ensemble - truth[None, :]), axis=0)
    if m_size < 2:
        return float(np.mean(term1))
    es = np.sort(ensemble, axis=0)
    wts = (2.0 * np.arange(m_size) - m_size + 1.0)[:, None]
    term2 = np.sum(wts * es, axis=0) / (m_size * (m_size - 1))
    return float(np.mean(term1 - term2))


def empirical_coverage(
    ensemble: np.ndarray,
    truth: np.ndarray,
    *,
    alpha: float = 0.90,
) -> float:
    """Empirical coverage C_alpha of the central prediction interval."""
    q_lo = 100.0 * (1.0 - alpha) / 2.0
    q_hi = 100.0 * (1.0 + alpha) / 2.0
    lo, hi = np.percentile(ensemble, [q_lo, q_hi], axis=0)
    return float(np.mean((truth >= lo) & (truth <= hi)))


def spread_error_bins(
    spread: np.ndarray,
    error: np.ndarray,
    *,
    nbins: int = 8,
) -> dict[str, np.ndarray | float]:
    """Quantile-binned RMS ensemble spread vs. RMS error of the ensemble mean."""
    s = np.asarray(spread, dtype=np.float64).ravel()
    e = np.asarray(error, dtype=np.float64).ravel()
    ok = np.isfinite(s) & np.isfinite(e)
    s, e = s[ok], e[ok]
    qs = np.quantile(s, np.linspace(0.0, 1.0, nbins + 1))
    bin_spread, bin_rmse = [], []
    for b in range(nbins):
        sel = (s >= qs[b]) & (s <= qs[b + 1] if b == nbins - 1 else s < qs[b + 1])
        bin_spread.append(float(np.sqrt(np.mean(s[sel] ** 2))))
        bin_rmse.append(float(np.sqrt(np.mean(e[sel] ** 2))))
    return {
        "bin_spread": np.asarray(bin_spread),
        "bin_rmse": np.asarray(bin_rmse),
        "rms_spread": float(np.sqrt(np.mean(s ** 2))),
        "rmse": float(np.sqrt(np.mean(e ** 2))),
    }


# ----------------------------------------------------------------------------- dynamical consistency
def vorticity_strain_conditional(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    mask: np.ndarray,
    dz_weights: np.ndarray,
    *,
    smooth_fwhm_km: float = 12.0,
    nx: int = 200,
    ny: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute conditional mean vertical velocity w (m d^-1) in (zeta/f, S/|f|) space."""
    deg_m = 111_195.0
    dx = deg_m * np.cos(np.radians(lat))[:, None] * np.gradient(lon)[None, :]
    dy = deg_m * np.gradient(lat)[:, None]
    ux, uy = np.gradient(u, axis=2) / dx, np.gradient(u, axis=1) / dy
    vx, vy = np.gradient(v, axis=2) / dx, np.gradient(v, axis=1) / dy

    sig = (0.0, smooth_fwhm_km * 1e3 / 2.3548 / dy.mean(), smooth_fwhm_km * 1e3 / 2.3548 / dx.mean())

    def smooth(arr: np.ndarray) -> np.ndarray:
        ok = np.isfinite(arr)
        if ok.all():
            return gaussian_filter(arr, sig)
        out = gaussian_filter(np.where(ok, arr, 0.0), sig) / np.maximum(
            gaussian_filter(ok.astype(float), sig), 1e-9
        )
        out[~ok] = np.nan
        return out

    f = 2.0 * EARTH_ROTATION_RATE_S * np.sin(np.radians(lat))[:, None]
    zeta_f = smooth(vx - uy) / f
    strain_f = np.hypot(smooth(ux - vy), smooth(vx + uy)) / np.abs(f)

    r = zeta_f[:, mask].ravel()
    s = strain_f[:, mask].ravel()
    w_md = w[:, mask].ravel() * 86_400.0
    wt = np.repeat(dz_weights, int(mask.sum()))
    ok = (r >= -1.0) & (r < 1.0) & (s >= 0.0) & (s < 1.0) & np.isfinite(w_md)

    ix = np.floor((r[ok] + 1.0) * (nx / 2.0)).astype(int)
    iy = np.floor(s[ok] * ny).astype(int)
    idx = ix * ny + iy
    counts = np.bincount(idx, weights=wt[ok], minlength=nx * ny).reshape(nx, ny)
    totals = np.bincount(idx, weights=(wt * w_md)[ok], minlength=nx * ny).reshape(nx, ny)
    cond_mean = np.where(counts > 0, totals / np.maximum(counts, 1e-12), np.nan)
    return cond_mean, counts


# ----------------------------------------------------------------------------- Seaglider SG681 validation
def depth_average_weights(dmax_m: float, depth_m: np.ndarray) -> np.ndarray:
    """Linear quadrature weights for 0..min(dmax_m, depth[-1]) piecewise-linear depth average."""
    depth = np.asarray(depth_m, dtype=np.float64)
    z = np.r_[0.0, depth]
    dmax = float(min(dmax_m, depth[-1]))
    fine = np.linspace(0.0, dmax, int(np.ceil(dmax)) + 1)
    eye = np.eye(len(depth), dtype=np.float64)
    padded = np.concatenate((eye[:, :1], eye), axis=-1)
    vals = np.apply_along_axis(lambda row: np.interp(fine, z, row), -1, padded)
    integrate = getattr(np, "trapezoid", np.trapz)
    return integrate(vals, fine, axis=-1) / dmax


def bilinear_sample(
    field: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
) -> np.ndarray:
    """Bilinearly sample (..., H, W) at target coordinates (px, py); NaN if any corner is missing."""
    arr = np.asarray(field, dtype=np.float64)
    fx = np.interp(px, lon, np.arange(len(lon)), left=np.nan, right=np.nan)
    fy = np.interp(py, lat, np.arange(len(lat)), left=np.nan, right=np.nan)
    out = np.full(arr.shape[:-2] + (len(px),), np.nan, dtype=np.float64)
    for k, (gx, gy) in enumerate(zip(fx, fy)):
        if not (np.isfinite(gx) and np.isfinite(gy)):
            continue
        i0 = int(min(np.floor(gy), len(lat) - 2))
        j0 = int(min(np.floor(gx), len(lon) - 2))
        wy, wx = gy - i0, gx - j0
        corners = arr[..., i0 : i0 + 2, j0 : j0 + 2]
        if not np.isfinite(corners).all():
            continue
        out[..., k] = (
            (1.0 - wy) * (1.0 - wx) * corners[..., 0, 0]
            + (1.0 - wy) * wx * corners[..., 0, 1]
            + wy * (1.0 - wx) * corners[..., 1, 0]
            + wy * wx * corners[..., 1, 1]
        )
    return out


def haversine_km(lon1: np.ndarray, lat1: np.ndarray, lon2: np.ndarray, lat2: np.ndarray) -> np.ndarray:
    lat_mid = np.radians(0.5 * (lat1 + lat2))
    return EARTH_RADIUS_KM * np.hypot((lon2 - lon1) * np.cos(lat_mid), lat2 - lat1) * np.pi / 180.0


def evaluate_glider_shear(
    u_rec: np.ndarray,
    u_ref: np.ndarray,
    *,
    ref_index: int = -1,
) -> dict[str, np.ndarray]:
    """Compute depth-resolved correlation and RMS amplitude ratio A(d) of vertical shear.

    u_rec, u_ref : shape (N_pairs, N_depths) cross-track velocity profiles ending at 900 m.
    """
    du_rec = u_rec - u_rec[:, [ref_index]]
    du_ref = u_ref - u_ref[:, [ref_index]]
    nz = u_rec.shape[1] - 1
    r = np.array([float(np.corrcoef(du_rec[:, k], du_ref[:, k])[0, 1]) for k in range(nz)])
    amp = np.sqrt(np.mean(du_rec[:, :nz] ** 2, axis=0)) / np.maximum(
        np.sqrt(np.mean(du_ref[:, :nz] ** 2, axis=0)), 1e-12
    )
    rmse = np.sqrt(np.mean((du_rec[:, :nz] - du_ref[:, :nz]) ** 2, axis=0))
    return {"shear_r": r, "amplitude_ratio": amp, "shear_rmse": rmse}
