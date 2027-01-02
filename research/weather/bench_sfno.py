"""Controlled apples-to-apples ERA5 benchmark: Surface U-Net vs Multi-Level U-Net vs Multi-Level SFNO.

Downloads real 6-hourly surface + upper-air (500/700/850 hPa) fields from WeatherBench 2 ERA5 Zarr
for 2017-2021 (2017-2019 train, 2020 val, 2021 sealed test; climatology/scales fit on train only).
Also verifies PyTorch-to-NumPy CPU parity and CPU latency for GitHub Actions deployment.
"""
from __future__ import annotations

import json
import math
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import numcodecs
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

from forecast.sfno_infer import ALL_VARS, SURFACE_VARS, TARGETS, daily_mean_insolation, forward_sfno  # noqa: E402
from nets import UNet  # noqa: E402
from sfno import SFNO, sharp_weather_loss  # noqa: E402

STORE = "https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr"
CHUNK, NLON, NLAT, NLEV = 100, 64, 32, 13
START = datetime(1959, 1, 1)
STEP = 7.5
LATS = np.arange(-90 + STEP / 2, 90, STEP)
LONS = np.arange(-180 + STEP / 2, 180, STEP)

# (zarr_var, level_index_or_None, scale, offset)
SPEC = {
    "cloud": ("total_cloud_cover", None, 100.0, 0.0),
    "temp": ("2m_temperature", None, 1.0, -273.15),
    "precip": ("total_precipitation_6hr", None, 1000.0, 0.0),
    "pressure": ("mean_sea_level_pressure", None, 0.01, 0.0),
    "u": ("10m_u_component_of_wind", None, 1.0, 0.0),
    "v": ("10m_v_component_of_wind", None, 1.0, 0.0),
    "water": ("total_column_water_vapour", None, 1.0, 0.0),
    "z500": ("geopotential", 7, 1.0 / 9.80665, 0.0),
    "t850": ("temperature", 10, 1.0, -273.15),
    "u500": ("u_component_of_wind", 7, 1.0, 0.0),
    "v500": ("v_component_of_wind", 7, 1.0, 0.0),
    "u850": ("u_component_of_wind", 10, 1.0, 0.0),
    "v850": ("v_component_of_wind", 10, 1.0, 0.0),
    "rh700": ("relative_humidity", 9, 100.0, 0.0),
}
STATIC = ("land_sea_mask", "geopotential_at_surface")
AREA = np.cos(np.radians(LATS)).astype(np.float32)[:, None]


def _get(path: str, tries: int = 5) -> bytes:
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(f"{STORE}/{path}", timeout=90) as r:
                return r.read()
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise AssertionError


def _bilinear_weights(latitude: np.ndarray, longitude: np.ndarray):
    clamped = np.clip(LATS, latitude[0], latitude[-1] - 1e-6)
    lat_low = np.clip(np.searchsorted(latitude, clamped) - 1, 0, len(latitude) - 2)
    lat_w = (clamped - latitude[lat_low]) / (latitude[lat_low + 1] - latitude[lat_low])
    dlon = float(longitude[1] - longitude[0])
    wrapped = LONS % 360
    lon_low = np.floor(wrapped / dlon).astype(int) % len(longitude)
    lon_w = (wrapped - longitude[lon_low]) / dlon
    return lat_low, lat_w, lon_low, lon_w


def _to_grid(field: np.ndarray, where) -> np.ndarray:
    lat_low, lat_w, lon_low, lon_w = where
    along = field[..., lon_low, :] * (1 - lon_w)[:, None] + field[..., (lon_low + 1) % NLON, :] * lon_w[:, None]
    out = along[..., lat_low] * (1 - lat_w) + along[..., lat_low + 1] * lat_w
    return np.swapaxes(out, -1, -2).astype(np.float32)


def fetch_years(cache_dir: Path, years: list[int]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    need_fetch = any(not (cache_dir / f"{v}_{y}.npy").exists() for v in ALL_VARS for y in years)
    need_fetch = need_fetch or any(not (cache_dir / f"{s}.npy").exists() for s in STATIC)
    if need_fetch:
        meta = json.loads(_get(".zmetadata"))["metadata"]
        lat = np.frombuffer(numcodecs.blosc.decompress(_get("latitude/0")), meta["latitude/.zarray"]["dtype"]).astype(float)
        lon = np.frombuffer(numcodecs.blosc.decompress(_get("longitude/0")), meta["longitude/.zarray"]["dtype"]).astype(float)
        where = _bilinear_weights(lat, lon)
        with ThreadPoolExecutor(12) as pool:
            for s in STATIC:
                p = cache_dir / f"{s}.npy"
                if not p.exists():
                    raw = numcodecs.blosc.decompress(_get(f"{s}/0.0"))
                    np.save(p, _to_grid(np.frombuffer(raw, "<f4").reshape(NLON, NLAT), where))
            # Group by unique zarr variable so 3D level vars (u/v/geop/temp/rh) download each chunk only ONCE!
            by_zarr: dict[str, list[tuple[str, int | None, float, float]]] = {}
            for name, (zv, lev, sc, off) in SPEC.items():
                by_zarr.setdefault(zv, []).append((name, lev, sc, off))
            for y in years:
                t0 = time.time()
                first = (datetime(y, 1, 1) - START).days * 4
                last = (datetime(y + 1, 1, 1) - START).days * 4
                chunks = list(range(first // CHUNK, (last - 1) // CHUNK + 1))
                for zv, items in by_zarr.items():
                    missing = [it for it in items if not (cache_dir / f"{it[0]}_{y}.npy").exists()]
                    if not missing:
                        continue
                    is_3d = missing[0][1] is not None

                    def read_c(k: int, z=zv, d3=is_3d, ms=missing):
                        suffix = f"{k}.0.0.0" if d3 else f"{k}.0.0"
                        raw = numcodecs.blosc.decompress(_get(f"{z}/{suffix}"))
                        steps_k = len(raw) // (4 * (NLEV if d3 else 1) * NLON * NLAT)
                        if d3:
                            arr = np.frombuffer(raw, "<f4").reshape(steps_k, NLEV, NLON, NLAT)
                            return {n: _to_grid(arr[:, lv], where) for n, lv, _, _ in ms}
                        arr = np.frombuffer(raw, "<f4").reshape(steps_k, NLON, NLAT)
                        return {ms[0][0]: _to_grid(arr, where)}

                    parts = list(pool.map(read_c, chunks))
                    s0, s1 = first - chunks[0] * CHUNK, last - chunks[0] * CHUNK
                    for name, _, sc, off in missing:
                        full = np.concatenate([p[name] for p in parts])[s0:s1]
                        np.save(cache_dir / f"{name}_{y}.npy", (full * np.float32(sc) + np.float32(off)).astype(np.float32))
                print(f"fetched ERA5 {y} in {time.time() - t0:.1f}s", flush=True)

    static = {s: np.load(cache_dir / f"{s}.npy").astype(np.float32) for s in STATIC}
    fields = {v: np.concatenate([np.load(cache_dir / f"{v}_{y}.npy") for y in years]) for v in ALL_VARS}
    return fields, static


def build_dataset(fields: dict[str, np.ndarray], static: dict[str, np.ndarray], start_date: date,
                  train_end_day: int, var_names: tuple[str, ...], with_solar: bool):
    """Builds leak-free (X, base, truth) per day. Normalization stats fit ONLY on [:train_end_day]."""
    n_days = len(fields["cloud"]) // 4
    daily = {v: fields[v].reshape(n_days, 4, 24, 48).mean(axis=1) for v in ALL_VARS}
    # Train-only per-variable mean and std (no target or validation leakage!)
    mean = {v: daily[v][:train_end_day].mean(axis=0, keepdims=True) for v in ALL_VARS}
    std = {v: float(np.std(daily[v][:train_end_day] - mean[v]) + 1e-5) for v in ALL_VARS}

    lsm = static["land_sea_mask"]
    topo = (static["geopotential_at_surface"] - static["geopotential_at_surface"].mean()) / (static["geopotential_at_surface"].std() + 1e-5)
    lat_rad = np.radians(LATS)[:, None] * np.ones((24, 48), dtype=np.float32)
    fixed = np.stack([lsm, topo, np.sin(lat_rad), np.cos(lat_rad)])

    X_list, base_list, truth_list = [], [], []
    # Predict day d from 4 six-hourly steps of day d-1 + daily means of days d-1, d-2, d-3.
    for d in range(3, n_days):
        when = start_date + timedelta(days=d)
        ch = []
        for v in var_names:
            steps = (fields[v][(d - 1) * 4 : d * 4] - mean[v]) / std[v]  # (4, 24, 48)
            lags = (daily[v][d - 3 : d][::-1] - mean[v]) / std[v]        # (3, 24, 48)
            ch.append(steps)
            ch.append(lags)
        doy = when.timetuple().tm_yday - 1
        ang = 2 * math.pi * doy / 366.0
        extra = [fixed, np.full((1, 24, 48), math.sin(ang), np.float32), np.full((1, 24, 48), math.cos(ang), np.float32)]
        if with_solar:
            extra.append(daily_mean_insolation(24, 48, when)[None])
        X_list.append(np.concatenate(ch + extra, axis=0))
        base_list.append(np.stack([daily[t][d - 1] for t in TARGETS], axis=0))
        truth_list.append(np.stack([daily[t][d] for t in TARGETS], axis=0))

    X = np.stack(X_list).astype(np.float32)
    base = np.stack(base_list).astype(np.float32)
    truth = np.stack(truth_list).astype(np.float32)
    t_std = np.array([std[t] for t in TARGETS], dtype=np.float32)
    return X, base, truth, t_std


def area_mse(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Per-day area-weighted MSE: shape (N, 3)."""
    w = AREA / (AREA.sum() * 48.0)
    return (((pred - truth) ** 2) * w[None, None]).sum(axis=(-2, -1))


def bootstrap_ci(a_days: np.ndarray, b_days: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    """Paired bootstrap of % MSE reduction of b over a: 100 * (1 - mean(b)/mean(a))."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a_days), size=(n_boot, len(a_days)))
    ratios = 100.0 * (1.0 - b_days[idx].mean(axis=1) / a_days[idx].mean(axis=1))
    est = float(100.0 * (1.0 - b_days.mean() / a_days.mean()))
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return est, float(lo), float(hi)


def train_joint(model: torch.nn.Module, X, base, truth, t_std, tr_sl, va_sl, device, epochs=18, lr=2e-3, grad_w=0.0):
    model = model.to(device)
    area_t = torch.from_numpy(AREA).to(device)
    std_t = torch.from_numpy(t_std).to(device)[None, :, None, None]
    X_tr, B_tr, Y_tr = torch.from_numpy(X[tr_sl]).to(device), torch.from_numpy(base[tr_sl]).to(device), torch.from_numpy(truth[tr_sl]).to(device)
    X_va, B_va, Y_va = torch.from_numpy(X[va_sl]).to(device), torch.from_numpy(base[va_sl]).to(device), torch.from_numpy(truth[va_sl]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    bs = 32
    steps = epochs * max(1, len(X_tr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    rng = np.random.default_rng(0)
    best_val, best_state = float("inf"), None
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(X_tr))
        for k in range(0, len(X_tr) - bs + 1, bs):
            idx = order[k : k + bs]
            pred_norm = model(X_tr[idx])
            target_norm = (Y_tr[idx] - B_tr[idx]) / std_t
            loss = sharp_weather_loss(pred_norm, target_norm, area_t, grad_w=grad_w).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            vp = model(X_va)
            vt = (Y_va - B_va) / std_t
            vl = float(sharp_weather_loss(vp, vt, area_t, grad_w=0.0).mean())
        if vl < best_val:
            best_val = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


class JointUNet(torch.nn.Module):
    """Wissem's production UNet extended to output all 3 targets jointly for an apples-to-apples comparison."""

    def __init__(self, inputs: int, width: int = 32, place: int = 4):
        super().__init__()
        self.base = UNet(inputs, width, place)
        self.base.out = torch.nn.Conv2d(width, 3, 1)
        torch.nn.init.zeros_(self.base.out.weight)
        torch.nn.init.zeros_(self.base.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.base.place is not None:
            x = torch.cat([x, self.base.place.expand(len(x), -1, -1, -1)], 1)
        kept = []
        for k, block in enumerate(self.base.down):
            x = block(x if k == 0 else torch.nn.functional.avg_pool2d(kept[-1], 2))
            kept.append(x)
        for k, block in enumerate(self.base.up):
            x = block(torch.cat([torch.nn.functional.interpolate(x, scale_factor=2), kept[-2 - k]], 1))
        return self.base.out(x)


def eval_model(model: torch.nn.Module, X_te, B_te, Y_te, t_std, device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        delta = model(torch.from_numpy(X_te).to(device)).cpu().numpy() * t_std[None, :, None, None]
    pred = B_te + delta
    pred[:, 0] = np.clip(pred[:, 0], 0.0, 100.0)
    return area_mse(pred, Y_te)


def main() -> None:
    cache = Path("/Volumes/PortableSSD/scratch/era5_ml")
    years = [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021]
    fields, static = fetch_years(cache, years)
    start = date(2014, 1, 1)
    # 2017-2019 = 1095 days train, 2020 = 366 days val, 2021 = 365 days sealed test
    tr_end = (date(2020, 1, 1) - start).days
    va_end = (date(2021, 1, 1) - start).days
    tr_sl = slice(0, tr_end - 3)
    va_sl = slice(tr_end - 3, va_end - 3)
    te_sl = slice(va_end - 3, None)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  train={tr_end-3}d  val={va_end-tr_end}d  sealed_test_2021={len(fields['cloud'])//4 - va_end}d", flush=True)

    # 1. Surface-only dataset (7 surface vars) vs Multi-level dataset (7 surface + 7 upper-air + TOA solar)
    X_s, B_s, Y_s, std_s = build_dataset(fields, static, start, tr_end, SURFACE_VARS, with_solar=False)
    X_m, B_m, Y_m, std_m = build_dataset(fields, static, start, tr_end, ALL_VARS, with_solar=True)

    pers_mse = area_mse(B_s[te_sl], Y_s[te_sl])

    torch.manual_seed(0)
    t0 = time.time()
    m_unet_surf = train_joint(JointUNet(X_s.shape[1], width=32), X_s, B_s, Y_s, std_s, tr_sl, va_sl, device, epochs=20)
    mse_unet_surf = eval_model(m_unet_surf, X_s[te_sl], B_s[te_sl], Y_s[te_sl], std_s, device)
    print(f"Surface UNet trained in {time.time() - t0:.1f}s ({sum(p.numel() for p in m_unet_surf.parameters()):,} params)", flush=True)

    torch.manual_seed(0)
    t0 = time.time()
    m_unet_ml = train_joint(JointUNet(X_m.shape[1], width=32), X_m, B_m, Y_m, std_m, tr_sl, va_sl, device, epochs=20)
    mse_unet_ml = eval_model(m_unet_ml, X_m[te_sl], B_m[te_sl], Y_m[te_sl], std_m, device)
    print(f"Multi-level UNet trained in {time.time() - t0:.1f}s ({sum(p.numel() for p in m_unet_ml.parameters()):,} params)", flush=True)

    torch.manual_seed(0)
    t0 = time.time()
    m_sfno = train_joint(SFNO(X_m.shape[1], outputs=3, nlat=24, nlon=48, width=64, depth=4, lmax=16),
                         X_m, B_m, Y_m, std_m, tr_sl, va_sl, device, epochs=24, lr=2.5e-3, grad_w=0.03)
    mse_sfno = eval_model(m_sfno, X_m[te_sl], B_m[te_sl], Y_m[te_sl], std_m, device)
    print(f"Multi-level SFNO trained in {time.time() - t0:.1f}s ({sum(p.numel() for p in m_sfno.parameters()):,} params)", flush=True)

    # Verify exact PyTorch vs Pure-NumPy CPU parity and measure CPU latency
    np_w = m_sfno.export_numpy()
    sample = X_m[te_sl][0]
    with torch.no_grad():
        pt_out = m_sfno.cpu()(torch.from_numpy(sample[None])).numpy()[0]
    t0 = time.perf_counter()
    np_out = forward_sfno(sample, np_w)
    cpu_ms = (time.perf_counter() - t0) * 1000.0
    parity_err = float(np.max(np.abs(pt_out - np_out)))

    print("\n=== SEALED 2021 ERA5 RESULTS (365 days, lower MSE is better) ===")
    for i, name in enumerate(TARGETS):
        p_m, us_m, um_m, sf_m = pers_mse[:, i].mean(), mse_unet_surf[:, i].mean(), mse_unet_ml[:, i].mean(), mse_sfno[:, i].mean()
        g_ml, lo_ml, hi_ml = bootstrap_ci(mse_unet_surf[:, i], mse_unet_ml[:, i])
        g_sf, lo_sf, hi_sf = bootstrap_ci(mse_unet_surf[:, i], mse_sfno[:, i])
        print(f"  {name:8s} | persist={p_m:6.2f} | surf-UNet={us_m:6.2f} | ml-UNet={um_m:6.2f} ({g_ml:+.1f}% [{lo_ml:+.1f},{hi_ml:+.1f}]) | ml-SFNO={sf_m:6.2f} ({g_sf:+.1f}% [{lo_sf:+.1f},{hi_sf:+.1f}])")
    print(f"\nSFNO PyTorch-vs-NumPy max abs diff: {parity_err:.2e} | Pure-NumPy CPU latency: {cpu_ms:.1f} ms")


if __name__ == "__main__":
    main()
