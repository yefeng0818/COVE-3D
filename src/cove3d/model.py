"""COVE-3D: Physics-informed probabilistic 3D ocean velocity generator.

Architecture (14.23M parameters):
  1. Shared four-stage ConvNeXt encoder (48, 96, 192, 384 channels; [2, 2, 4, 2] blocks).
  2. Spatially gated feature-wise linear modulation (Gated FiLM) injecting 2-D Gaussian noise at
     the bottleneck and two deep decoder stages (noise_dims = [24, 16, 12, 0]).
  3. Separate horizontal (u, v) and vertical (w) heads combining 2-D coefficient fields with
     K = 16 learnable vertical basis functions evaluated at 15 depth levels (0.5-1,040.2 m).
  4. Spread-calibration head predicting positive scaling factors s(x, d) separately for (u, v)
     and w relative to the zero-noise reference member R_c^(0).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cove3d.features import compute_ssh_features, normalize_features


# ----------------------------------------------------------------------------- ConvNeXt building blocks
class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(1, keepdim=True)
        var = (x - mean).square().mean(1, keepdim=True)
        x = (x - mean) * torch.rsqrt(var + self.eps)
        return x * self.weight[:, None, None] + self.bias[:, None, None]


class GRN(nn.Module):
    """Global Response Normalization (ConvNeXt V2)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mag = torch.linalg.vector_norm(x, dim=(2, 3), keepdim=True)
        norm = mag / (mag.mean(dim=1, keepdim=True) + 1e-6)
        return x + self.gamma * (x * norm) + self.beta


class DropPath(nn.Module):
    def __init__(self, probability: float) -> None:
        super().__init__()
        self.probability = float(probability)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.probability == 0.0:
            return x
        keep = 1.0 - self.probability
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x * rand.floor() / keep


class ConvNeXtBlock(nn.Module):
    def __init__(self, channels: int, drop_path: float = 0.0) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels)
        self.norm = LayerNorm2d(channels)
        self.expand = nn.Conv2d(channels, 4 * channels, kernel_size=1)
        self.activation = nn.GELU()
        self.grn = GRN(4 * channels)
        self.project = nn.Conv2d(4 * channels, channels, kernel_size=1)
        self.drop_path = DropPath(drop_path) if drop_path else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.depthwise(x)
        x = self.norm(x)
        x = self.expand(x)
        x = self.activation(x)
        x = self.grn(x)
        x = self.project(x)
        return residual + self.drop_path(x)


class EncoderStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, blocks: int, drop_path: float) -> None:
        super().__init__()
        self.blocks = nn.Sequential(*(ConvNeXtBlock(in_channels, drop_path) for _ in range(blocks)))
        self.downsample = nn.Sequential(
            LayerNorm2d(in_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        skip = self.blocks(x)
        return skip, self.downsample(skip)


# ----------------------------------------------------------------------------- Gated FiLM stochastic decoder
class ContextGatedNoiseFiLM(nn.Module):
    """Spatially gated FiLM stochastic modulation:
        h_tilde = h * (1 + a * tanh(gamma)) + a * (beta + delta),
    where ``a = scale * sigmoid(gate_net(h))``.
    """

    def __init__(self, channels: int, noise_dim: int = 16) -> None:
        super().__init__()
        self.noise_dim = int(noise_dim)
        self.noise_net = nn.Sequential(
            nn.Conv2d(noise_dim, channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, 3 * channels, kernel_size=3, padding=1),
        )
        self.gate_net = nn.Sequential(
            nn.Conv2d(channels, max(channels // 2, 16), kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(max(channels // 2, 16), channels, kernel_size=1),
        )
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.25))

    def forward(
        self,
        x: torch.Tensor,
        context_gate: torch.Tensor,
        noise: torch.Tensor | None = None,
        anchor_members: int | None = None,
    ) -> torch.Tensor:
        if noise is None:
            noise = torch.randn(
                x.shape[0],
                self.noise_dim,
                x.shape[-2],
                x.shape[-1],
                device=x.device,
                dtype=x.dtype,
            )
            if anchor_members:
                noise = noise.reshape(-1, anchor_members, *noise.shape[1:])
                noise = torch.cat((torch.zeros_like(noise[:, :1]), noise[:, 1:]), dim=1).reshape(
                    x.shape[0], *noise.shape[2:]
                )
        gamma, beta, add = self.noise_net(noise).chunk(3, dim=1)
        amp = self.scale * context_gate
        return x * (1.0 + amp * torch.tanh(gamma)) + amp * (beta + add)


class StochasticDecoderStage(nn.Module):
    """Decoder stage fusing deterministic encoder skip features with Gated FiLM latents."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        blocks: int,
        drop_path: float,
        noise_dim: int = 0,
    ) -> None:
        super().__init__()
        self.pre = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            LayerNorm2d(out_channels),
        )
        self.fuse = nn.Conv2d(out_channels + skip_channels, out_channels, kernel_size=1)
        self.noise_film = (
            ContextGatedNoiseFiLM(out_channels, noise_dim=noise_dim) if noise_dim > 0 else None
        )
        self.blocks = nn.Sequential(*(ConvNeXtBlock(out_channels, drop_path) for _ in range(blocks)))

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
        num_members: int,
        stochastic: bool = True,
        anchor: bool = False,
    ) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.pre(x)
        b_size = skip.shape[0]
        skip_exp = (
            skip[:, None]
            .expand(b_size, num_members, *skip.shape[1:])
            .reshape(b_size * num_members, *skip.shape[1:])
        )
        h = self.fuse(torch.cat((x, skip_exp), dim=1))
        if self.noise_film is not None and stochastic:
            gate = torch.sigmoid(self.noise_film.gate_net(h))
            h = self.noise_film(h, gate, anchor_members=num_members if anchor else None)
        return self.blocks(h)


# ----------------------------------------------------------------------------- COVE-3D model
class COVE3D(nn.Module):
    """Single-step probabilistic 3D ocean velocity generator."""

    def __init__(
        self,
        depth_m: np.ndarray | torch.Tensor,
        target_mean: np.ndarray | torch.Tensor,
        target_std: np.ndarray | torch.Tensor,
        *,
        in_channels: int = 7,
        base_channels: int = 48,
        blocks: tuple[int, ...] = (2, 2, 4, 2),
        basis_rank: int = 16,
        drop_path_rate: float = 0.05,
        noise_dims: tuple[int, ...] = (24, 16, 12, 0),
        spread_head: bool = True,
    ) -> None:
        super().__init__()
        depths = torch.as_tensor(depth_m, dtype=torch.float32)
        tmean = torch.as_tensor(target_mean, dtype=torch.float32)
        tstd = torch.as_tensor(target_std, dtype=torch.float32)
        if depths.ndim != 1 or tmean.shape != (3 * len(depths),) or tstd.shape != (3 * len(depths),):
            raise ValueError("Incompatible depth_m, target_mean, or target_std shapes")

        self.nz = int(depths.numel())
        self.in_channels = int(in_channels)
        self.basis_rank = int(basis_rank)
        self.register_buffer("depth_m", depths, persistent=True)
        self.register_buffer("target_mean", tmean, persistent=True)
        self.register_buffer("target_std", tstd, persistent=True)

        widths = [base_channels * (2 ** i) for i in range(len(blocks))]
        rates = torch.linspace(0.0, drop_path_rate, len(blocks)).tolist()

        # Shared deterministic encoder
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, widths[0], kernel_size=3, stride=2, padding=1),
            LayerNorm2d(widths[0]),
        )
        self.encoders = nn.ModuleList(
            EncoderStage(widths[i], widths[i + 1], blocks[i], rates[i])
            for i in range(len(widths) - 1)
        )
        self.bottleneck = nn.Sequential(
            *(ConvNeXtBlock(widths[-1], rates[-1]) for _ in range(blocks[-1]))
        )

        # Bottleneck Gated FiLM injection
        self.bottleneck_noise = (
            ContextGatedNoiseFiLM(widths[-1], noise_dim=noise_dims[0]) if noise_dims[0] > 0 else None
        )
        self.bottleneck_post = ConvNeXtBlock(widths[-1], rates[-1])

        # Multi-scale stochastic decoder
        self.decoders = nn.ModuleList()
        for dec_idx, enc_idx in enumerate(range(len(widths) - 2, -1, -1)):
            nd = noise_dims[dec_idx + 1] if (dec_idx + 1) < len(noise_dims) else 0
            self.decoders.append(
                StochasticDecoderStage(
                    widths[enc_idx + 1],
                    widths[enc_idx],
                    widths[enc_idx],
                    blocks[enc_idx],
                    rates[enc_idx],
                    noise_dim=nd,
                )
            )

        self.restore = nn.Sequential(
            nn.Conv2d(widths[0], widths[0], kernel_size=3, padding=1),
            LayerNorm2d(widths[0]),
            nn.GELU(),
            ConvNeXtBlock(widths[0], rates[0]),
        )

        # Separate K-rank learnable vertical basis heads for (u, v) and w
        self.uv_coef_head = nn.Conv2d(widths[0], 2 * basis_rank, kernel_size=1)
        self.uv_depth_basis = nn.Sequential(
            nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 2 * basis_rank)
        )
        self.uv_depth_bias = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 2))

        self.w_coef_head = nn.Conv2d(widths[0], basis_rank, kernel_size=1)
        self.w_depth_basis = nn.Sequential(
            nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, basis_rank)
        )
        self.w_depth_bias = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 1))

        # Spread-calibration head predicting positive s(x, d) for (u, v) and w
        self.spread_head = bool(spread_head)
        if self.spread_head:
            self.spread_net = nn.Sequential(
                nn.Conv2d(self.in_channels + widths[0], 32, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(32, 32, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(32, 2 * 5, kernel_size=1),
            )

        self.apply(self._initialize)
        if self.spread_head:
            nn.init.zeros_(self.spread_net[-1].weight)
            nn.init.zeros_(self.spread_net[-1].bias)
        nn.init.zeros_(self.uv_coef_head.weight)
        nn.init.zeros_(self.uv_coef_head.bias)
        nn.init.zeros_(self.uv_depth_bias[-1].weight)
        nn.init.zeros_(self.uv_depth_bias[-1].bias)
        nn.init.zeros_(self.w_coef_head.weight)
        nn.init.zeros_(self.w_coef_head.bias)
        nn.init.zeros_(self.w_depth_bias[-1].weight)
        nn.init.zeros_(self.w_depth_bias[-1].bias)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _depth_features(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        depth = self.depth_m.to(device=device, dtype=dtype)
        dmax = self.depth_m[-1].to(device=device, dtype=dtype).clamp_min(1.0)
        frac = depth / dmax
        return torch.stack(
            (frac, torch.log1p(depth / 100.0), torch.sin(math.pi * frac), torch.cos(math.pi * frac)),
            dim=-1,
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h = self.stem(x)
        skips = []
        for enc in self.encoders:
            skip, h = enc(h)
            skips.append(skip)
        return self.bottleneck(h), skips

    def decode(
        self,
        bottleneck: torch.Tensor,
        skips: list[torch.Tensor],
        outsize: tuple[int, int],
        num_members: int,
        stochastic: bool = True,
        anchor: bool = False,
    ) -> torch.Tensor:
        b_size = bottleneck.shape[0]
        h = (
            bottleneck[:, None]
            .expand(b_size, num_members, *bottleneck.shape[1:])
            .reshape(b_size * num_members, *bottleneck.shape[1:])
        )
        if self.bottleneck_noise is not None and stochastic:
            gate = torch.sigmoid(self.bottleneck_noise.gate_net(bottleneck))
            gate_exp = (
                gate[:, None]
                .expand(b_size, num_members, *gate.shape[1:])
                .reshape(b_size * num_members, *gate.shape[1:])
            )
            h = self.bottleneck_noise(h, gate_exp, anchor_members=num_members if anchor else None)
        h = self.bottleneck_post(h)

        for decoder, skip in zip(self.decoders, reversed(skips)):
            h = decoder(h, skip, num_members=num_members, stochastic=stochastic, anchor=anchor)

        h = F.interpolate(h, size=outsize, mode="bilinear", align_corners=False)
        h = self.restore(h)

        df = self._depth_features(h.dtype, h.device)
        uv_coef = self.uv_coef_head(h).reshape(b_size * num_members, 2, self.basis_rank, *outsize)
        uv_basis = self.uv_depth_basis(df).reshape(self.nz, 2, self.basis_rank).permute(1, 0, 2)
        uv_bias = self.uv_depth_bias(df).transpose(0, 1)
        uv = torch.einsum("bckhw,czk->bczhw", uv_coef, uv_basis) + uv_bias[None, :, :, None, None]

        w_coef = self.w_coef_head(h).reshape(b_size * num_members, self.basis_rank, *outsize)
        w_basis = self.w_depth_basis(df)
        w = torch.einsum("bkhw,zk->bzhw", w_coef, w_basis) + self.w_depth_bias(df).flatten()[
            None, :, None, None
        ]

        out = torch.cat((uv.reshape(b_size * num_members, 2 * self.nz, *outsize), w), dim=1)
        return out.reshape(b_size, num_members, 3 * self.nz, *outsize)

    def spread_scale(self, inputs: torch.Tensor, skip0: torch.Tensor) -> torch.Tensor:
        """Predict positive spread calibration s(x, d) shared across (u, v) and separate for w."""
        size = inputs.shape[-2:]
        ctx = torch.cat(
            (inputs, F.interpolate(skip0, size=size, mode="bilinear", align_corners=False)), dim=1
        )
        coef = self.spread_net(ctx).reshape(inputs.shape[0], 2, 5, *size)
        df = self._depth_features(coef.dtype, coef.device)
        phi = torch.cat((torch.ones_like(df[:, :1]), df), dim=1)
        log_s = torch.einsum("bcjhw,zj->bczhw", coef, phi)
        s = torch.exp(3.0 * torch.tanh(log_s / 3.0))
        return torch.cat((s[:, 0], s[:, 0], s[:, 1]), dim=1)

    def forward(
        self,
        inputs: torch.Tensor,
        num_members: int = 1,
        stochastic: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Forward pass returning standardized (``norm``) and physical (``phys``, m/s) 3D ensembles."""
        if inputs.ndim != 4 or inputs.shape[1] != self.in_channels:
            raise ValueError(f"Expected (B, {self.in_channels}, H, W), got {tuple(inputs.shape)}")
        bottleneck, skips = self.encode(inputs)
        out: dict[str, torch.Tensor] = {}
        if self.spread_head and stochastic:
            raw = self.decode(
                bottleneck, skips, inputs.shape[-2:], num_members=num_members + 1, stochastic=True, anchor=True
            )
            ref = raw[:, :1]
            scale = self.spread_scale(inputs, skips[0])
            norm = ref + scale[:, None] * (raw[:, 1:] - ref)
            out["spread_scale"] = scale
        else:
            norm = self.decode(
                bottleneck, skips, inputs.shape[-2:], num_members=num_members, stochastic=stochastic
            )
        mean = self.target_mean.to(dtype=norm.dtype, device=norm.device)
        std = self.target_std.to(dtype=norm.dtype, device=norm.device)
        out["norm"] = norm
        out["phys"] = mean[None, None, :, None, None] + norm * std[None, None, :, None, None]
        return out


def load_cove3d(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
    stats: dict | None = None,
) -> tuple[COVE3D, dict]:
    """Load a pretrained COVE-3D checkpoint (e.g., ``weights/cove3d.pt``)."""
    ck = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    st = ck.get("statistics", stats)
    if st is None:
        raise ValueError("Checkpoint lacks embedded statistics; pass stats from configs/normalization.json")
    model = COVE3D(
        st["center_depth_m"],
        st["target"]["mean"],
        st["target"]["std"],
        **ck["model_cfg"],
    )
    model.load_state_dict(ck["model"], strict=True)
    model.eval().requires_grad_(False).to(device)
    return model, st


@torch.inference_mode()
def predict_ensemble(
    model: COVE3D,
    stats: dict,
    ssh_m: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    *,
    members: int = 32,
    chunk: int = 4,
    seed: int = 20261216,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate an M-member 3D current ensemble from a single gridded SSH map.

    Returns
    -------
    ensemble : np.ndarray, shape (members, 45, H, W), float32
        Physical velocities [u(15), v(15), w(15)] in m s^-1.
    valid : np.ndarray, shape (H, W), bool
        Valid finite-feature mask.
    """
    device = next(model.parameters()).device
    feats, valid = compute_ssh_features(ssh_m, lon, lat)
    x = torch.from_numpy(normalize_features(feats, valid, stats)[None]).to(device)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)
    parts = []
    use_amp = device.type == "cuda"
    for start in range(0, members, chunk):
        n = min(chunk, members - start)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            parts.append(model(x, num_members=n, stochastic=True)["phys"][0].float().cpu().numpy())
    return np.concatenate(parts, axis=0), valid
