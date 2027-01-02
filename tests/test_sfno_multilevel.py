"""Tests for pure-NumPy SFNO spherical harmonics, solar insolation, and GFS multi-level byte-range parsing."""
from datetime import date

import numpy as np

from forecast.multilevel import parse_gfs_idx
from forecast.sfno_infer import daily_mean_insolation, forward_sfno, sht_basis, solar_insolation


def test_sht_basis_orthonormal_round_trip():
    nlat, nlon, lmax = 24, 48, 12
    P_fwd, P_inv, lats = sht_basis(nlat, nlon, lmax)
    assert P_fwd.shape == (lmax, lmax, nlat) and P_inv.shape == (lmax, lmax, nlat)
    # A band-limited zonal + wave-2 spherical field must round-trip to machine precision through SHT -> ISHT.
    lat_r = np.radians(lats)[:, None]
    lon_r = np.radians(np.linspace(-180 + 180 / nlon, 180 - 180 / nlon, nlon))[None, :]
    field = (np.cos(lat_r) ** 2 * np.cos(2 * lon_r) + 0.5 * np.sin(lat_r)).astype(np.float32)
    spec_lon = np.fft.rfft(field, axis=1, norm="ortho")[:, :lmax]
    coeffs = np.einsum("hm,mlh->lm", spec_lon, P_fwd)
    recon_lon = np.zeros((nlat, nlon // 2 + 1), dtype=np.complex64)
    recon_lon[:, :lmax] = np.einsum("lm,mlh->hm", coeffs, P_inv)
    recon = np.fft.irfft(recon_lon, n=nlon, axis=1, norm="ortho")
    assert np.max(np.abs(recon - field)) < 1e-4


def test_solar_insolation_seasons_and_poles():
    june = daily_mean_insolation(24, 48, date(2026, 6, 21))
    dec = daily_mean_insolation(24, 48, date(2026, 12, 21))
    # North pole (row -1) is sunlit in June and dark in December; South pole (row 0) is reversed.
    assert june[-1].mean() > 0.35 and june[0].mean() < 1e-4
    assert dec[0].mean() > 0.35 and dec[-1].mean() < 1e-4
    noon = solar_insolation(24, 48, date(2026, 3, 20), utc_hour=12.0)
    assert noon.max() > 0.98 and noon.min() == 0.0


def test_numpy_sfno_forward_shape_and_finite():
    rng = np.random.default_rng(7)
    cin, width, cout, nlat, nlon, lmax = 12, 16, 3, 24, 48, 10
    weights = {
        "lmax": np.array(lmax, dtype=np.int32),
        "n_blocks": np.array(1, dtype=np.int32),
        "place": rng.normal(0, 0.1, (4, nlat, nlon)).astype(np.float32),
        "stem.weight": rng.normal(0, 0.1, (width, cin + 4)).astype(np.float32),
        "stem.bias": np.zeros(width, dtype=np.float32),
        "blocks.0.norm1.weight": np.ones(width, dtype=np.float32),
        "blocks.0.norm1.bias": np.zeros(width, dtype=np.float32),
        "blocks.0.spec_re": rng.normal(0, 0.05, (lmax, width, width)).astype(np.float32),
        "blocks.0.spec_im": rng.normal(0, 0.05, (lmax, width, width)).astype(np.float32),
        "blocks.0.local_dw.weight": rng.normal(0, 0.1, (width, 3, 3)).astype(np.float32),
        "blocks.0.local_dw.bias": np.zeros(width, dtype=np.float32),
        "blocks.0.local_pw.weight": rng.normal(0, 0.1, (width, width)).astype(np.float32),
        "blocks.0.local_pw.bias": np.zeros(width, dtype=np.float32),
        "blocks.0.norm2.weight": np.ones(width, dtype=np.float32),
        "blocks.0.norm2.bias": np.zeros(width, dtype=np.float32),
        "blocks.0.mlp1.weight": rng.normal(0, 0.1, (width * 2, width)).astype(np.float32),
        "blocks.0.mlp1.bias": np.zeros(width * 2, dtype=np.float32),
        "blocks.0.mlp2.weight": rng.normal(0, 0.1, (width, width * 2)).astype(np.float32),
        "blocks.0.mlp2.bias": np.zeros(width, dtype=np.float32),
        "head_norm.weight": np.ones(width, dtype=np.float32),
        "head_norm.bias": np.zeros(width, dtype=np.float32),
        "head.weight": rng.normal(0, 0.1, (cout, width)).astype(np.float32),
        "head.bias": np.zeros(cout, dtype=np.float32),
    }
    x = rng.normal(0, 1, (cin, nlat, nlon)).astype(np.float32)
    y = forward_sfno(x, weights)
    assert y.shape == (cout, nlat, nlon)
    assert np.isfinite(y).all()


def test_parse_gfs_idx_extracts_exact_byte_ranges():
    sample = "\n".join([
        "1:0:d=2026123000:PRMSL:mean sea level:anl:",
        "2:412000:d=2026123000:HGT:500 mb:anl:",
        "3:850000:d=2026123000:TMP:850 mb:anl:",
        "4:1200000:d=2026123000:RH:700 mb:anl:",
        "5:1650000:d=2026123000:TMP:2 m above ground:anl:",
    ])
    ranges = parse_gfs_idx(sample)
    assert ranges["pressure"] == (0, 411999)
    assert ranges["z500"] == (412000, 849999)
    assert ranges["t850"] == (850000, 1199999)
    assert ranges["rh700"] == (1200000, 1649999)
    assert ranges["temp"] == (1650000, None)
