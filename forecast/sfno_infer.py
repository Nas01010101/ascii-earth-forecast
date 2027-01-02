"""Pure-NumPy Spherical Fourier Neural Operator (SFNO) + local residual inference for CPU daily runs.

Implements an exact discrete real Spherical Harmonic Transform (SHT / ISHT) using orthonormal associated
Legendre functions from scipy.special so GitHub Actions CPU runs global spherical inference with zero PyTorch.
"""
from __future__ import annotations

import math
from datetime import date

import numpy as np
from scipy.special import erf, lpmv

SURFACE_VARS = ("cloud", "temp", "precip", "pressure", "u", "v", "water")
UPPER_VARS = ("z500", "t850", "u500", "v500", "u850", "v850", "rh700")
ALL_VARS = SURFACE_VARS + UPPER_VARS
TARGETS = ("cloud", "temp", "pressure")


def sht_basis(nlat: int, nlon: int, lmax: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Area-weighted exact analysis/synthesis Legendre matrices (P_fwd, P_inv, lats) on equirectangular centres.

    P_inv[m, l, lat] evaluates orthonormal P_l^m(sin lat).
    P_fwd[m, l, lat] is the area-weighted least-squares dual so SHT -> ISHT is exact (to 1e-6) for degree < lmax.
    """
    lmax = min(nlat - 1, nlon // 2 + 1) if lmax is None else min(lmax, nlat - 1, nlon // 2 + 1)
    mmax = min(lmax, nlon // 2 + 1)
    lats = np.linspace(-90.0 + 90.0 / nlat, 90.0 - 90.0 / nlat, nlat, dtype=np.float64)
    sin_lat = np.sin(np.radians(lats))
    w = np.cos(np.radians(lats))
    w = w * (2.0 / w.sum())
    P_inv = np.zeros((mmax, lmax, nlat), dtype=np.float64)
    P_fwd = np.zeros((mmax, lmax, nlat), dtype=np.float64)
    for m in range(mmax):
        cols = []
        for l in range(m, lmax):
            log_norm = 0.5 * (math.log(2 * l + 1) - math.log(2.0) + math.lgamma(l - m + 1) - math.lgamma(l + m + 1))
            vec = math.exp(log_norm) * lpmv(m, l, sin_lat)
            P_inv[m, l] = vec
            cols.append(vec)
        # Solve exact area-weighted dual (A^T W A + eps I)^(-1) A^T W for this zonal wavenumber m
        A = np.stack(cols, axis=1)  # (nlat, L_m)
        AW = A.T * w[None, :]
        gram = AW @ A + 1e-8 * np.eye(A.shape[1])
        dual = np.linalg.solve(gram, AW)  # (L_m, nlat)
        P_fwd[m, m:lmax] = dual
    return P_fwd.astype(np.float32), P_inv.astype(np.float32), lats.astype(np.float32)


def solar_insolation(nlat: int, nlon: int, when: date, utc_hour: float = 12.0) -> np.ndarray:
    """Normalized top-of-atmosphere solar zenith cosine (0..1) on the (nlat, nlon) grid."""
    doy = when.timetuple().tm_yday
    decl = math.radians(23.44) * math.sin(2.0 * math.pi * (doy - 81) / 365.25)
    lats = np.radians(np.linspace(-90.0 + 90.0 / nlat, 90.0 - 90.0 / nlat, nlat))[:, None]
    lons = np.radians(np.linspace(-180.0 + 180.0 / nlon, 180.0 - 180.0 / nlon, nlon))[None, :]
    sub_lon = math.radians((12.0 - utc_hour) * 15.0)
    cos_z = np.sin(lats) * math.sin(decl) + np.cos(lats) * math.cos(decl) * np.cos(lons - sub_lon)
    return np.clip(cos_z, 0.0, 1.0).astype(np.float32)


def daily_mean_insolation(nlat: int, nlon: int, when: date) -> np.ndarray:
    """Mean diurnal TOA insolation over the 4 synoptic steps (00, 06, 12, 18 UTC)."""
    return sum(solar_insolation(nlat, nlon, when, h) for h in (0.0, 6.0, 12.0, 18.0)) * np.float32(0.25)


def _gelu(x: np.ndarray) -> np.ndarray:
    return (0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))).astype(np.float32)


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Channel-wise LayerNorm over axis 0 for (C, H, W)."""
    mean = x.mean(axis=0, keepdims=True)
    var = x.var(axis=0, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * w[:, None, None] + b[:, None, None]


def _wrap_pad(x: np.ndarray) -> np.ndarray:
    return np.pad(np.pad(x, ((0, 0), (0, 0), (1, 1)), mode="wrap"), ((0, 0), (1, 1), (0, 0)), mode="edge")


def _conv1x1(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    # w: (Cout, Cin), x: (Cin, H, W)
    return np.tensordot(w, x, axes=([1], [0])) + b[:, None, None]


def _dwconv3x3(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    # Depthwise 3x3 conv with spherical wrapping: w is (C, 3, 3)
    padded = _wrap_pad(x)
    win = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))  # (C, H, W, 3, 3)
    return np.einsum("chwij,cij->chw", win, w, optimize=True) + b[:, None, None]


def _sht_block(x: np.ndarray, weights: dict, prefix: str, P_fwd: np.ndarray, P_inv: np.ndarray) -> np.ndarray:
    """One SFNO + local spherical depthwise residual block on (C, H, W)."""
    nlat, nlon = x.shape[1], x.shape[2]
    mmax = P_fwd.shape[0]
    h = _layer_norm(x, weights[f"{prefix}.norm1.weight"], weights[f"{prefix}.norm1.bias"])

    # 1. Global Spherical Harmonic spectral branch: rfft along lon -> exact dual Legendre projection along lat
    spec_lon = np.fft.rfft(h, axis=2, norm="ortho")[..., :mmax]  # (C, H, M) complex
    coeffs = np.einsum("chm,mlh->clm", spec_lon, P_fwd, optimize=True)
    wr = weights[f"{prefix}.spec_re"]
    wi = weights[f"{prefix}.spec_im"]
    cr, ci = coeffs.real, coeffs.imag
    out_r = np.einsum("clm,ldc->dlm", cr, wr, optimize=True) - np.einsum("clm,ldc->dlm", ci, wi, optimize=True)
    out_i = np.einsum("clm,ldc->dlm", cr, wi, optimize=True) + np.einsum("clm,ldc->dlm", ci, wr, optimize=True)
    mixed = out_r + 1j * out_i
    lat_spec = np.einsum("clm,mlh->chm", mixed, P_inv, optimize=True)
    full_spec = np.zeros((x.shape[0], nlat, nlon // 2 + 1), dtype=np.complex64)
    full_spec[..., :mmax] = lat_spec
    global_part = np.fft.irfft(full_spec, n=nlon, axis=2, norm="ortho").astype(np.float32)

    # 2. Local spherical depthwise-separable conv branch for sharp fronts & topography
    local_part = _dwconv3x3(h, weights[f"{prefix}.local_dw.weight"], weights[f"{prefix}.local_dw.bias"])
    local_part = _conv1x1(_gelu(local_part), weights[f"{prefix}.local_pw.weight"], weights[f"{prefix}.local_pw.bias"])

    y = x + global_part + local_part
    # 3. Pointwise channel MLP with residual skip
    z = _layer_norm(y, weights[f"{prefix}.norm2.weight"], weights[f"{prefix}.norm2.bias"])
    z = _conv1x1(_gelu(_conv1x1(z, weights[f"{prefix}.mlp1.weight"], weights[f"{prefix}.mlp1.bias"])),
                 weights[f"{prefix}.mlp2.weight"], weights[f"{prefix}.mlp2.bias"])
    return (y + z).astype(np.float32)


def forward_sfno(x: np.ndarray, weights: dict) -> np.ndarray:
    """Runs frozen SFNO weights on input (Cin, H, W) -> output (Cout, H, W) using NumPy + SciPy only."""
    nlat, nlon = x.shape[1], x.shape[2]
    lmax = int(weights["lmax"])
    n_blocks = int(weights["n_blocks"])
    P_fwd, P_inv, _ = sht_basis(nlat, nlon, lmax)
    h = np.concatenate([x, weights["place"]], axis=0) if "place" in weights else x
    h = _conv1x1(h, weights["stem.weight"], weights["stem.bias"])
    for k in range(n_blocks):
        h = _sht_block(h, weights, f"blocks.{k}", P_fwd, P_inv)
    h = _layer_norm(h, weights["head_norm.weight"], weights["head_norm.bias"])
    return _conv1x1(h, weights["head.weight"], weights["head.bias"]).astype(np.float32)
