"""Multiscale optimal interpolation for SWOT altimetry.

Maps SWOT KaRIn Level-3 filtered SLA swaths (or simulated OSSE swaths) onto daily 00 UTC
gridded SSH maps without relying on DUACS:

  Step 1 (Coarse-scale background):
    Global space-time OI over a +/-10-day window on 0.25 deg x 0.15 deg per-pass SLA
    superobservations, with a two-component covariance model fitted to LLC4320 SLA,
    independent superobservation error variance of 10 cm^2, and shared pass bias variance
    of 1 cm^2.

  Step 2 (Fine-scale residual correction):
    Interpolate the step-1 SLA background to each observation pixel (bilinear in space,
    linear in time), remove the area-weighted mean residual of each pass, aggregate into
    ~6-km bins (0.09375 deg x 0.054 deg), and run tiled local OI over a +/-3-day window
    with 0.25 cm^2 superobservation error variance.

  SSH restoration:
    SSH = background SLA + fine-scale increment + mean SSH (training-period mean SSH for
    OSSE, or SWOT Level-3 mean dynamic topography for real observations).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial import cKDTree

from cove3d.utils import DAY_S, EARTH_RADIUS_KM


@dataclass(frozen=True)
class CovarianceComponent:
    var_m2: float
    L_km: float
    T_days: float
    p: float


@dataclass
class FineOIParams:
    components: list[CovarianceComponent]
    obs_error_var_m2: float = 2.5e-5
    window_days: float = 3.0
    bin_lon_deg: float = 0.09375
    bin_lat_deg: float = 0.054
    tile_px: int = 48
    overlap_px: int = 16
    halo_factor: float = 3.5
    max_obs: int = 6000
    noise_per_superobs: bool = True
    meta: dict = field(default_factory=dict)

    @property
    def total_var(self) -> float:
        return float(sum(c.var_m2 for c in self.components))

    def cov(self, r_km: np.ndarray, dt_days: np.ndarray) -> np.ndarray:
        return covariance_kernel(self.components, r_km, dt_days)


def covariance_kernel(
    components: list[CovarianceComponent],
    r_km: np.ndarray,
    dt_days: np.ndarray,
) -> np.ndarray:
    """Evaluate sum_j sigma_j^2 * exp(-r^2 / (2 L_j^2) - (|tau| / T_j)^p_j)."""
    out = np.zeros_like(r_km, dtype=np.float64)
    abs_dt = np.abs(dt_days)
    for c in components:
        out = out + c.var_m2 * np.exp(-0.5 * (r_km / c.L_km) ** 2 - (abs_dt / c.T_days) ** c.p)
    return out


def parse_oi_params(cfg: dict) -> tuple[dict, FineOIParams]:
    """Parse ``configs/oi_params.json`` into step-1 dict and step-2 ``FineOIParams``."""
    s1 = dict(cfg["step1_background"])
    s1["components"] = [
        CovarianceComponent(c["var_m2"], c["L_km"], c["T_days"], c["p"]) for c in s1["components"]
    ]
    s2_raw = cfg["step2_finescale"]
    s2 = FineOIParams(
        components=[
            CovarianceComponent(c["var_m2"], c["L_km"], c["T_days"], c["p"])
            for c in s2_raw["components"]
        ],
        obs_error_var_m2=float(s2_raw["obs_error_var_m2"]),
        window_days=float(s2_raw["window_days"]),
        bin_lon_deg=float(s2_raw["bin_lon_deg"]),
        bin_lat_deg=float(s2_raw["bin_lat_deg"]),
        tile_px=int(s2_raw.get("tile_px", 48)),
        overlap_px=int(s2_raw.get("overlap_px", 16)),
        halo_factor=float(s2_raw.get("halo_factor", 3.5)),
        max_obs=int(s2_raw.get("max_obs", 6000)),
        noise_per_superobs=bool(s2_raw.get("noise_per_superobs", True)),
        meta=dict(s2_raw),
    )
    return s1, s2


def make_superobs(
    lon: np.ndarray,
    lat: np.ndarray,
    time_s: np.ndarray,
    values: np.ndarray,
    bin_lon_deg: float,
    bin_lat_deg: float,
    area: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate one pass's valid pixels into lon/lat superobservations."""
    ix = np.floor(lon / bin_lon_deg).astype(np.int64)
    iy = np.floor(lat / bin_lat_deg).astype(np.int64)
    key = (ix - ix.min()) * (iy.max() - iy.min() + 1) + (iy - iy.min())
    _, inv, count = np.unique(key, return_inverse=True, return_counts=True)
    w = np.ones_like(lon, dtype=np.float64) if area is None else np.asarray(area, dtype=np.float64)
    w_sum = np.bincount(inv, weights=w)

    def avg(arr: np.ndarray) -> np.ndarray:
        return np.bincount(inv, weights=w * arr) / w_sum

    return avg(lon), avg(lat), avg(time_s), avg(values), count


def remove_pass_constant(residuals: np.ndarray, area: np.ndarray) -> tuple[np.ndarray, float]:
    """Remove the area-weighted mean residual of a single swath pass."""
    mean_c = float(np.sum(area * residuals) / np.sum(area))
    return residuals - mean_c, mean_c


def _sphere_xyz_km(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    lo, la = np.deg2rad(lon), np.deg2rad(lat)
    return EARTH_RADIUS_KM * np.stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)), axis=-1)


def _chord_distance_km(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(2.0 * EARTH_RADIUS_KM ** 2 - 2.0 * (a @ b.T), 0.0))


# ----------------------------------------------------------------------------- Step 1: Coarse background
def analyse_background(
    step1_cfg: dict,
    lon: np.ndarray,
    lat: np.ndarray,
    mask: np.ndarray,
    t0_epoch_s: float,
    obs: dict[str, np.ndarray],
    *,
    err_stride: int = 8,
    chunk: int = 6000,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Global step-1 OI estimating the daily coarse-scale SLA background from SWOT alone."""
    comps: list[CovarianceComponent] = step1_cfg["components"]
    dt = (obs["time"] - t0_epoch_s) / DAY_S
    use = np.abs(dt) <= float(step1_cfg["window_days"])
    stats = {"n_obs": int(use.sum()), "n_pass": int(len(np.unique(obs["pass_id"][use])))}
    sla = np.full(mask.shape, np.nan, dtype=np.float64)
    err = np.ones(mask.shape, dtype=np.float64)
    if not use.any():
        return sla, err, stats

    xyz_obs = _sphere_xyz_km(obs["lon"][use], obs["lat"][use])
    y_obs = obs["y"][use]
    dt_obs = dt[use]
    pid = obs["pass_id"][use]

    cov_oo = covariance_kernel(comps, _chord_distance_km(xyz_obs, xyz_obs), dt_obs[:, None] - dt_obs[None, :])
    cov_oo[np.diag_indices_from(cov_oo)] += float(step1_cfg["obs_error_var_m2"])
    cov_oo += float(step1_cfg["pass_bias_var_m2"]) * (pid[:, None] == pid[None, :])
    chol = cho_factor(cov_oo, lower=True, check_finite=False)
    alpha = cho_solve(chol, y_obs, check_finite=False)

    gy, gx = np.meshgrid(lat, lon, indexing="ij")
    xyz_grid = _sphere_xyz_km(gx[mask], gy[mask])
    est = np.empty(len(xyz_grid), dtype=np.float64)
    for start in range(0, len(xyz_grid), chunk):
        c_go = covariance_kernel(comps, _chord_distance_km(xyz_grid[start : start + chunk], xyz_obs), -dt_obs[None, :])
        est[start : start + chunk] = c_go @ alpha
    sla[mask] = est

    # Normalized analysis error variance evaluated on a coarse lattice and interpolated
    iy = np.arange(0, len(lat), err_stride)
    ix = np.arange(0, len(lon), err_stride)
    if iy[-1] != len(lat) - 1:
        iy = np.r_[iy, len(lat) - 1]
    if ix[-1] != len(lon) - 1:
        ix = np.r_[ix, len(lon) - 1]
    cy, cx = np.meshgrid(lat[iy], lon[ix], indexing="ij")
    c_go_coarse = covariance_kernel(
        comps, _chord_distance_km(_sphere_xyz_km(cx.ravel(), cy.ravel()), xyz_obs), -dt_obs[None, :]
    )
    v_mat = solve_triangular(chol[0], c_go_coarse.T, lower=True, check_finite=False)
    total_var = sum(c.var_m2 for c in comps)
    err_coarse = (1.0 - np.sum(v_mat * v_mat, axis=0) / total_var).reshape(cy.shape)
    err = np.clip(RegularGridInterpolator((lat[iy], lon[ix]), err_coarse)((gy, gx)), 0.0, 1.0)
    stats.update(sla_sd_cm=float(100.0 * np.nanstd(est)), err_mean=float(err[mask].mean()))
    return sla, err, stats


# ----------------------------------------------------------------------------- Step 2: Fine-scale correction
def analyse_finescale(
    params: FineOIParams,
    lon: np.ndarray,
    lat: np.ndarray,
    valid: np.ndarray,
    t0_epoch_s: float,
    obs: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Tiled local step-2 OI estimating the fine-scale SLA increment from pass residuals."""
    ny, nx = len(lat), len(lon)
    inc = np.zeros((ny, nx), dtype=np.float64)
    err = np.ones((ny, nx), dtype=np.float64)
    age = np.full((ny, nx), np.inf, dtype=np.float64)

    dt_all = (obs["time"] - t0_epoch_s) / DAY_S
    use = np.abs(dt_all) <= params.window_days
    ox, oy, od, on = (obs[k][use] for k in ("lon", "lat", "d", "n"))
    odt, opid = dt_all[use], obs["pass_id"][use]
    if ox.size == 0:
        return inc, err, age, {"n_obs": 0, "n_pass": 0}

    halo_km = params.halo_factor * max(c.L_km for c in params.components)
    gx, gy = np.meshgrid(lon, lat)

    # Nearest-observation age (hours) within 5 km per pass
    for pid in np.unique(opid):
        sel = opid == pid
        lat0 = np.deg2rad(oy[sel].mean())
        tree = cKDTree(
            np.c_[EARTH_RADIUS_KM * np.cos(lat0) * np.deg2rad(ox[sel]), EARTH_RADIUS_KM * np.deg2rad(oy[sel])]
        )
        dist, _ = tree.query(
            np.c_[
                EARTH_RADIUS_KM * np.cos(lat0) * np.deg2rad(gx.ravel()),
                EARTH_RADIUS_KM * np.deg2rad(gy.ravel()),
            ],
            distance_upper_bound=5.0,
        )
        hit = np.isfinite(dist).reshape(ny, nx)
        age = np.where(hit, np.minimum(age, abs(float(np.median(odt[sel]))) * 24.0), age)

    tile, ov = params.tile_px, params.overlap_px
    stats = {"n_obs": int(ox.size), "n_pass": int(len(np.unique(opid))), "max_tile_obs": 0, "tiles_capped": 0}
    inc_w = np.zeros((ny, nx), dtype=np.float64)
    err_w = np.zeros((ny, nx), dtype=np.float64)
    w_sum = np.zeros((ny, nx), dtype=np.float64)

    def ramp(n: int, lo: int, hi: int) -> np.ndarray:
        idx = np.arange(n, dtype=np.float64)
        return np.clip(np.minimum((idx + lo + 1.0) / (ov + 1.0), (n - idx + hi) / (ov + 1.0)), 1e-3, 1.0)

    for y0 in range(0, ny, tile):
        for x0 in range(0, nx, tile):
            ya, yb = max(y0 - ov, 0), min(y0 + tile + ov, ny)
            xa, xb = max(x0 - ov, 0), min(x0 + tile + ov, nx)
            sl = (slice(ya, yb), slice(xa, xb))
            taper = np.outer(
                ramp(yb - ya, ov if ya == 0 else 0, ov if yb == ny else 0),
                ramp(xb - xa, ov if xa == 0 else 0, ov if xb == nx else 0),
            )
            vm = valid[sl]
            if not vm.any():
                continue

            tlon, tlat = gx[sl][vm], gy[sl][vm]
            lon0, lat0_deg = float(tlon.mean()), float(tlat.mean())
            cos_lat0 = np.cos(np.deg2rad(lat0_deg))
            px = EARTH_RADIUS_KM * cos_lat0 * np.deg2rad(tlon - lon0)
            py = EARTH_RADIUS_KM * np.deg2rad(tlat - lat0_deg)
            qx = EARTH_RADIUS_KM * cos_lat0 * np.deg2rad(ox - lon0)
            qy = EARTH_RADIUS_KM * np.deg2rad(oy - lat0_deg)

            near = (
                (qx >= px.min() - halo_km)
                & (qx <= px.max() + halo_km)
                & (qy >= py.min() - halo_km)
                & (qy <= py.max() + halo_km)
            )
            idx = np.flatnonzero(near)
            if idx.size == 0:
                err_w[sl] += taper
                w_sum[sl] += taper
                continue
            if idx.size > params.max_obs:
                idx = idx[np.argsort(np.abs(odt[idx]), kind="stable")[: params.max_obs]]
                stats["tiles_capped"] += 1
            stats["max_tile_obs"] = max(stats["max_tile_obs"], int(idx.size))

            qx_s, qy_s, dt_s = qx[idx], qy[idx], odt[idx]
            r_oo = np.hypot(qx_s[:, None] - qx_s[None, :], qy_s[:, None] - qy_s[None, :])
            cov_oo = params.cov(r_oo, dt_s[:, None] - dt_s[None, :])
            diag_err = params.obs_error_var_m2 if params.noise_per_superobs else params.obs_error_var_m2 / on[idx]
            cov_oo[np.diag_indices_from(cov_oo)] += diag_err
            chol = cho_factor(cov_oo, lower=True, check_finite=False)
            alpha = cho_solve(chol, od[idx], check_finite=False)

            r_go = np.hypot(px[:, None] - qx_s[None, :], py[:, None] - qy_s[None, :])
            c_go = params.cov(r_go, -dt_s[None, :])
            tile_inc = np.zeros(vm.shape, dtype=np.float64)
            tile_inc[vm] = c_go @ alpha
            v_mat = solve_triangular(chol[0], c_go.T, lower=True, check_finite=False)
            tile_err = np.ones(vm.shape, dtype=np.float64)
            tile_err[vm] = 1.0 - np.sum(v_mat * v_mat, axis=0) / params.total_var

            inc_w[sl] += taper * tile_inc
            err_w[sl] += taper * tile_err
            w_sum[sl] += taper

    good = w_sum > 0
    inc = np.where(good, inc_w / np.maximum(w_sum, 1e-12), 0.0)
    err = np.where(good, err_w / np.maximum(w_sum, 1e-12), 1.0)
    return np.where(valid, inc, 0.0), np.clip(err, 0.0, 1.0), age, stats


# ----------------------------------------------------------------------------- Background interpolation helper
class BackgroundSeries:
    """Daily 00 UTC step-1 SLA background maps interpolated bilinearly in space and linearly in time."""

    def __init__(self, bg_dir: str | Path, lon: np.ndarray, lat: np.ndarray) -> None:
        self.bg_dir = Path(bg_dir)
        self.lon = lon
        self.lat = lat
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    @staticmethod
    def _day_tag(epoch_s: int) -> str:
        return str(np.datetime64(int(epoch_s), "s").astype("datetime64[D]")).replace("-", "")

    def day(self, epoch_s: int) -> tuple[np.ndarray, np.ndarray]:
        key = int(epoch_s)
        if key not in self._cache:
            with np.load(self.bg_dir / f"{self._day_tag(key)}.npz") as z:
                self._cache[key] = (z["sla"].astype(np.float64), z["err"].astype(np.float64))
        return self._cache[key]

    def interpolate_points(self, time_s: np.ndarray, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        out = np.full(time_s.shape, np.nan, dtype=np.float64)
        day0 = (time_s // DAY_S).astype(np.int64) * DAY_S
        for d in np.unique(day0):
            sel = day0 == d
            frac = (time_s[sel] - d) / DAY_S
            pts = np.c_[lat[sel], lon[sel]]
            ia = RegularGridInterpolator((self.lat, self.lon), self.day(int(d))[0], bounds_error=False, fill_value=np.nan)
            ib = RegularGridInterpolator(
                (self.lat, self.lon), self.day(int(d) + DAY_S)[0], bounds_error=False, fill_value=np.nan
            )
            out[sel] = ia(pts) * (1.0 - frac) + ib(pts) * frac
        return out
