"""PyTorch Spherical Fourier Neural Operator (SFNO) + local spherical residual hybrid.

Designed for 1-to-1 numerical parity with forecast/sfno_infer.py (pure NumPy + SciPy CPU inference)
and supports joint multi-target prediction (cloud, temp, pressure) from surface + upper-air fields.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from forecast.sfno_infer import sht_basis


def wrap_pad(x: torch.Tensor, k: int = 1) -> torch.Tensor:
    return F.pad(F.pad(x, (k, k, 0, 0), mode="circular"), (0, 0, k, k), mode="replicate")


class ChannelLayerNorm(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, unbiased=False, keepdim=True)
        return ((x - mean) / torch.sqrt(var + self.eps)) * self.weight[None, :, None, None] + self.bias[None, :, None, None]


class SFNOBlock(nn.Module):
    """Global spectral spherical harmonic mixing + local spherical depthwise-separable residual + channel MLP."""

    def __init__(self, width: int, lmax: int, mlp_ratio: int = 2):
        super().__init__()
        self.norm1 = ChannelLayerNorm(width)
        scale = 1.0 / math.sqrt(width * 2)
        self.spec_re = nn.Parameter(torch.randn(lmax, width, width) * scale)
        self.spec_im = nn.Parameter(torch.randn(lmax, width, width) * scale)
        self.local_dw = nn.Conv2d(width, width, 3, groups=width)
        self.local_pw = nn.Conv2d(width, width, 1)
        self.norm2 = ChannelLayerNorm(width)
        hidden = width * mlp_ratio
        self.mlp1 = nn.Conv2d(width, hidden, 1)
        self.mlp2 = nn.Conv2d(hidden, width, 1)
        nn.init.zeros_(self.mlp2.weight)
        nn.init.zeros_(self.mlp2.bias)

    def forward(self, x: torch.Tensor, P_fwd: torch.Tensor, P_inv: torch.Tensor) -> torch.Tensor:
        nlon = x.shape[-1]
        mmax = P_fwd.shape[0]
        h = self.norm1(x)

        # Global SHT -> harmonic degree mixing -> ISHT
        spec_lon = torch.fft.rfft(h, dim=-1, norm="ortho")[..., :mmax]  # (B, C, H, M) complex
        cr_in = torch.einsum("bchm,mlh->bclm", spec_lon.real, P_fwd)
        ci_in = torch.einsum("bchm,mlh->bclm", spec_lon.imag, P_fwd)
        out_r = torch.einsum("bclm,ldc->bdlm", cr_in, self.spec_re) - torch.einsum("bclm,ldc->bdlm", ci_in, self.spec_im)
        out_i = torch.einsum("bclm,ldc->bdlm", cr_in, self.spec_im) + torch.einsum("bclm,ldc->bdlm", ci_in, self.spec_re)
        lat_r = torch.einsum("bclm,mlh->bchm", out_r, P_inv)
        lat_i = torch.einsum("bclm,mlh->bchm", out_i, P_inv)
        full = torch.zeros(x.shape[0], x.shape[1], x.shape[2], nlon // 2 + 1, dtype=torch.complex64, device=x.device)
        full[..., :mmax] = torch.complex(lat_r, lat_i)
        global_part = torch.fft.irfft(full, n=nlon, dim=-1, norm="ortho")

        # Local spherical depthwise-separable branch
        local_part = self.local_pw(F.gelu(self.local_dw(wrap_pad(h))))
        y = x + global_part + local_part

        # Channel MLP
        z = self.norm2(y)
        z = self.mlp2(F.gelu(self.mlp1(z)))
        return y + z


class SFNO(nn.Module):
    """Compact global Spherical Fourier Neural Operator predicting `outputs` fields jointly."""

    def __init__(self, inputs: int, outputs: int = 3, nlat: int = 24, nlon: int = 48,
                 width: int = 64, depth: int = 4, lmax: int = 16, place: int = 4):
        super().__init__()
        self.nlat, self.nlon = nlat, nlon
        self.lmax = min(lmax, nlat - 1, nlon // 2 + 1)
        P_fwd, P_inv, _ = sht_basis(nlat, nlon, self.lmax)
        self.register_buffer("P_fwd", torch.from_numpy(P_fwd))
        self.register_buffer("P_inv", torch.from_numpy(P_inv))
        self.place = nn.Parameter(torch.zeros(1, place, nlat, nlon)) if place else None
        self.stem = nn.Conv2d(inputs + place, width, 1)
        self.blocks = nn.ModuleList([SFNOBlock(width, self.lmax) for _ in range(depth)])
        self.head_norm = ChannelLayerNorm(width)
        self.head = nn.Conv2d(width, outputs, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.place is not None:
            x = torch.cat([x, self.place.expand(len(x), -1, -1, -1)], dim=1)
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h, self.P_fwd, self.P_inv)
        return self.head(self.head_norm(h))

    def export_numpy(self) -> dict[str, np.ndarray]:
        """Exports frozen weights matching forecast.sfno_infer.forward_sfno exactly."""
        out: dict[str, np.ndarray] = {
            "lmax": np.array(self.lmax, dtype=np.int32),
            "n_blocks": np.array(len(self.blocks), dtype=np.int32),
            "stem.weight": self.stem.weight.detach().cpu().numpy()[:, :, 0, 0],
            "stem.bias": self.stem.bias.detach().cpu().numpy(),
            "head_norm.weight": self.head_norm.weight.detach().cpu().numpy(),
            "head_norm.bias": self.head_norm.bias.detach().cpu().numpy(),
            "head.weight": self.head.weight.detach().cpu().numpy()[:, :, 0, 0],
            "head.bias": self.head.bias.detach().cpu().numpy(),
        }
        if self.place is not None:
            out["place"] = self.place.detach().cpu().numpy()[0]
        for k, blk in enumerate(self.blocks):
            p = f"blocks.{k}"
            out[f"{p}.norm1.weight"] = blk.norm1.weight.detach().cpu().numpy()
            out[f"{p}.norm1.bias"] = blk.norm1.bias.detach().cpu().numpy()
            out[f"{p}.spec_re"] = blk.spec_re.detach().cpu().numpy()
            out[f"{p}.spec_im"] = blk.spec_im.detach().cpu().numpy()
            out[f"{p}.local_dw.weight"] = blk.local_dw.weight.detach().cpu().numpy()[:, 0]
            out[f"{p}.local_dw.bias"] = blk.local_dw.bias.detach().cpu().numpy()
            out[f"{p}.local_pw.weight"] = blk.local_pw.weight.detach().cpu().numpy()[:, :, 0, 0]
            out[f"{p}.local_pw.bias"] = blk.local_pw.bias.detach().cpu().numpy()
            out[f"{p}.norm2.weight"] = blk.norm2.weight.detach().cpu().numpy()
            out[f"{p}.norm2.bias"] = blk.norm2.bias.detach().cpu().numpy()
            out[f"{p}.mlp1.weight"] = blk.mlp1.weight.detach().cpu().numpy()[:, :, 0, 0]
            out[f"{p}.mlp1.bias"] = blk.mlp1.bias.detach().cpu().numpy()
            out[f"{p}.mlp2.weight"] = blk.mlp2.weight.detach().cpu().numpy()[:, :, 0, 0]
            out[f"{p}.mlp2.bias"] = blk.mlp2.bias.detach().cpu().numpy()
        return out


def sharp_weather_loss(pred: torch.Tensor, truth: torch.Tensor, area: torch.Tensor, grad_w: float = 0.04) -> torch.Tensor:
    """Area-weighted MSE plus spherical finite-difference gradient loss to preserve crisp fronts and clouds."""
    w = area / (area.sum() * pred.shape[-1])
    mse = (((pred - truth) ** 2) * w).sum(dim=(-2, -1))
    if grad_w <= 0:
        return mse
    # Periodic longitude gradient + latitude gradient
    dx_p = pred - torch.roll(pred, 1, dims=-1)
    dx_t = truth - torch.roll(truth, 1, dims=-1)
    dy_p = pred[..., 1:, :] - pred[..., :-1, :]
    dy_t = truth[..., 1:, :] - truth[..., :-1, :]
    g_lon = (((dx_p - dx_t) ** 2) * w).sum(dim=(-2, -1))
    w_lat = area[..., 1:, :] / (area[..., 1:, :].sum() * pred.shape[-1])
    g_lat = (((dy_p - dy_t) ** 2) * w_lat).sum(dim=(-2, -1))
    return mse + grad_w * (g_lon + g_lat)
