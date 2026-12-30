"""Composite physics-informed probabilistic loss for COVE-3D.

Combines:
  1. Native-scale Fair CRPS on standardized (u, v) and w across all 15 depths
  2. Multi-scale average-pooled Fair CRPS at 2x2 and 4x4 spatial scales
  3. Horizontal-gradient vector Energy Score
  4. Physical vertical-shear Fair CRPS across 6 intervals spanning 50-500 m
  5. Explicit 3D incompressible continuity soft constraint relative to filtered LLC4320 residual
"""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from cove3d.utils import depth_weights, interpolate_depth


def fair_crps_map(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Elementwise unbiased fair CRPS for pred (B, M, C, H, W) and target (B, C, H, W)."""
    m_size = pred.shape[1]
    term1 = (pred - target[:, None]).abs().mean(dim=1)
    if m_size < 2:
        return term1
    diff = (pred[:, :, None] - pred[:, None, :]).abs()
    term2 = diff.sum(dim=(1, 2)) / (2.0 * m_size * (m_size - 1))
    return term1 - term2


def vector_energy_score_map(
    pred_vec: torch.Tensor,
    target_vec: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Multivariate fair Energy Score over vector dimension dim=2.

    pred_vec:   (B, M, D, C, H, W)
    target_vec: (B, D, C, H, W)
    Returns (B, C, H, W).
    """
    m_size = pred_vec.shape[1]
    t1 = torch.sqrt((pred_vec - target_vec[:, None]).square().sum(dim=2) + eps).mean(dim=1)
    if m_size < 2:
        return t1
    diff_sq = (pred_vec[:, :, None] - pred_vec[:, None, :]).square().sum(dim=3)
    eye = torch.eye(m_size, device=pred_vec.device, dtype=torch.bool)[None, :, :, None, None, None]
    pair_norm = torch.where(eye, torch.zeros_like(diff_sq), torch.sqrt(diff_sq + eps))
    t2 = pair_norm.sum(dim=(1, 2)) / (2.0 * m_size * (m_size - 1))
    return t1 - t2


def _masked_depth_mean(
    field_map: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    per_pixel = (field_map * weights[None, None, :, None, None]).sum(dim=2)
    m = mask[:, None].to(field_map.dtype)
    denom = m.sum(dim=(-2, -1)).clamp_min(1.0)
    return ((per_pixel * m).sum(dim=(-2, -1)) / denom).mean()


def _horizontal_grads(x: torch.Tensor) -> torch.Tensor:
    dx = x[..., :-1, 1:] - x[..., :-1, :-1]
    dy = x[..., 1:, :-1] - x[..., :-1, :-1]
    return torch.stack((dx, dy), dim=-4)


def _pooled_crps(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
    kernel: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    b_size, m_size, c_all, h, w = pred.shape
    nz = c_all // 3
    m_pool = F.avg_pool2d(mask[:, None].to(pred.dtype), kernel_size=kernel, stride=kernel)
    valid_pool = m_pool[:, 0] > 0.99
    if not valid_pool.any():
        z = pred.new_zeros(())
        return z, z
    p_pool = F.avg_pool2d(
        pred.reshape(b_size * m_size, c_all, h, w), kernel_size=kernel, stride=kernel
    ).reshape(b_size, m_size, c_all, valid_pool.shape[-2], valid_pool.shape[-1])
    t_pool = F.avg_pool2d(target, kernel_size=kernel, stride=kernel)
    crps = fair_crps_map(p_pool, t_pool).reshape(b_size, 3, nz, *valid_pool.shape[-2:])
    return (
        _masked_depth_mean(crps[:, :2], valid_pool, weights),
        _masked_depth_mean(crps[:, 2:], valid_pool, weights),
    )


class MultiScale3DProbabilisticLoss:
    """Full COVE-3D composite probabilistic training objective."""

    def __init__(
        self,
        stats: dict,
        *,
        uv_weight: float = 1.0,
        w_weight: float = 0.60,
        multiscale_weight: float = 0.25,
        grad_es_weight: float = 0.30,
        shear_weight: float = 0.35,
        continuity_weight: float = 0.02,
    ) -> None:
        self.depth = np.asarray(stats["center_depth_m"], dtype=np.float64)
        self.grid_nodes = np.asarray(stats["primary_nodes_m"], dtype=np.float64)
        self.dw_full, _ = depth_weights(self.depth)
        self.dw_nodes, self.iw_nodes = depth_weights(self.grid_nodes)
        self.dz_nodes = np.diff(self.grid_nodes)

        self.target_std = np.asarray(stats["target"]["std"], dtype=np.float32)
        self.shear_std = np.asarray(stats["primary_shear"]["std"], dtype=np.float32).reshape(2, 6)

        self.uv_weight = float(uv_weight)
        self.w_weight = float(w_weight)
        self.multiscale_weight = float(multiscale_weight)
        self.grad_es_weight = float(grad_es_weight)
        self.shear_weight = float(shear_weight)
        self.continuity_weight = float(continuity_weight)

    def __call__(
        self,
        phys_pred: torch.Tensor,
        phys_target: torch.Tensor,
        mask: torch.Tensor,
        dx: torch.Tensor | None = None,
        dy: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        pred = phys_pred.float()
        targ = phys_target.float()
        b_size, m_size, c_all, h, w = pred.shape
        nz = c_all // 3
        dev = pred.device

        scale = torch.as_tensor(self.target_std, device=dev, dtype=torch.float32)
        dw = torch.as_tensor(self.dw_full, device=dev, dtype=torch.float32)
        p_norm = pred / scale[None, None, :, None, None]
        t_norm = targ / scale[None, :, None, None]

        # 1. Native-scale Fair CRPS
        crps_map = fair_crps_map(p_norm, t_norm).reshape(b_size, 3, nz, h, w)
        uv_crps = _masked_depth_mean(crps_map[:, :2], mask, dw)
        w_crps = _masked_depth_mean(crps_map[:, 2:], mask, dw)

        # 2. Multi-scale pooled Fair CRPS (2x2 and 4x4)
        uv_ms2, w_ms2 = _pooled_crps(p_norm, t_norm, mask, dw, kernel=2)
        uv_ms4, w_ms4 = _pooled_crps(p_norm, t_norm, mask, dw, kernel=4)
        ms_loss = 0.5 * (self.uv_weight * (uv_ms2 + uv_ms4) + self.w_weight * (w_ms2 + w_ms4))

        # 3. Horizontal-gradient vector Energy Score
        g_mask = mask[:, :-1, :-1] & mask[:, :-1, 1:] & mask[:, 1:, :-1]
        es_grad = vector_energy_score_map(
            _horizontal_grads(p_norm), _horizontal_grads(t_norm)
        ).reshape(b_size, 3, nz, h - 1, w - 1)
        grad_es_loss = self.uv_weight * _masked_depth_mean(
            es_grad[:, :2], g_mask, dw
        ) + self.w_weight * _masked_depth_mean(es_grad[:, 2:], g_mask, dw)

        # 4. Vertical-shear Fair CRPS across 6 intervals (50-500 m)
        uv_p = pred[:, :, : 2 * nz].reshape(b_size, m_size, 2, nz, h, w)
        uv_t = targ[:, : 2 * nz].reshape(b_size, 2, nz, h, w)
        coarse_p = interpolate_depth(uv_p, self.depth, self.grid_nodes)
        coarse_t = interpolate_depth(uv_t, self.depth, self.grid_nodes)
        dz = torch.as_tensor(self.dz_nodes, device=dev, dtype=torch.float32)
        ss = torch.as_tensor(self.shear_std, device=dev, dtype=torch.float32)
        iw = torch.as_tensor(self.iw_nodes, device=dev, dtype=torch.float32)
        sh_p = (-torch.diff(coarse_p, dim=3) / dz[None, None, None, :, None, None]) / ss[
            None, None, :, :, None, None
        ]
        sh_t = (-torch.diff(coarse_t, dim=2) / dz[None, None, :, None, None]) / ss[
            None, :, :, None, None
        ]
        sh_crps = fair_crps_map(
            sh_p.reshape(b_size, m_size, 12, h, w), sh_t.reshape(b_size, 12, h, w)
        ).reshape(b_size, 2, 6, h, w)
        shear_loss = _masked_depth_mean(sh_crps, mask, iw)

        total = (
            self.uv_weight * uv_crps
            + self.w_weight * w_crps
            + self.multiscale_weight * ms_loss
            + self.grad_es_weight * grad_es_loss
            + self.shear_weight * shear_loss
        )

        # 5. Soft 3D incompressible continuity constraint
        cont_val = 0.0
        if self.continuity_weight > 0.0:
            if dx is None or dy is None:
                raise ValueError("continuity_weight > 0 requires per-row dx and dy grid spacings")
            dx_r = dx.float().to(dev)[:, :-1]
            dy_r = dy.float().to(dev)[:, :-1]
            dz_f = torch.as_tensor(np.diff(self.depth), device=dev, dtype=torch.float32)

            def divergence(u: torch.Tensor, v: torch.Tensor, w_field: torch.Tensor, lead: int):
                shape = (dx_r.shape[0],) + (1,) * (lead - 1) + (1, dx_r.shape[1], 1)
                u_m = 0.5 * (u[..., :-1, :, :] + u[..., 1:, :, :])
                v_m = 0.5 * (v[..., :-1, :, :] + v[..., 1:, :, :])
                du_dx = (u_m[..., :-1, 1:] - u_m[..., :-1, :-1]) / dx_r.reshape(shape)
                dv_dy = (v_m[..., 1:, :-1] - v_m[..., :-1, :-1]) / dy_r.reshape(shape)
                dw_dd = (w_field[..., 1:, :-1, :-1] - w_field[..., :-1, :-1, :-1]) / dz_f.reshape(
                    (1,) * lead + (-1, 1, 1)
                )
                return du_dx + dv_dy - dw_dd

            div_p = divergence(pred[:, :, :nz], pred[:, :, nz : 2 * nz], pred[:, :, 2 * nz :], lead=2)
            div_t = divergence(targ[:, :nz], targ[:, nz : 2 * nz], targ[:, 2 * nz :], lead=1)
            # Scaled by 1e-6 s^-1 so continuity_weight=0.02 corresponds to lambda_cont = 2e4 s
            cont_loss = ((div_p - div_t[:, None]) / 1e-6).abs().mean(dim=1)
            m_g = g_mask[:, None].float()
            cont_term = (cont_loss * m_g).sum() / (m_g.sum().clamp_min(1.0) * (nz - 1))
            total = total + self.continuity_weight * cont_term
            cont_val = float(cont_term.detach())

        logs = {
            "total": float(total.detach()),
            "uv_crps": float(uv_crps.detach()),
            "w_crps": float(w_crps.detach()),
            "ms": float(ms_loss.detach()),
            "grad_es": float(grad_es_loss.detach()),
            "shear": float(shear_loss.detach()),
            "cont": cont_val,
        }
        return total, logs
