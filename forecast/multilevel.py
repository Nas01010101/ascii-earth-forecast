"""Multi-level global (GFS 0.25 deg / Open-Meteo upper air) and 2.5 km Montreal HRDPS ingestion.

Zero API keys required:
  - Open-Meteo GFS upper-air variables ride inside the same location quota as surface fields.
  - AWS S3 NOAA GFS 0.25 deg (.idx byte-range lookup) supports high-resolution global fields with no rate limit.
  - Open-Meteo gem_hrdps_continental serves ECCC 2.5 km forecasts over Montreal / southern Quebec.
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np

GFS_S3 = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
OPEN_METEO_GFS = "https://api.open-meteo.com/v1/gfs"
OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"

# Surface + 7 synoptic upper-air fields matching WeatherBench 2 ERA5 levels (500, 700, 850 hPa).
MULTILEVEL_API_VARS = {
    "cloud": "cloud_cover",
    "temp": "temperature_2m",
    "precip": "precipitation",
    "pressure": "pressure_msl",
    "speed": "wind_speed_10m",
    "direction": "wind_direction_10m",
    "water": "total_column_integrated_water_vapour",
    "z500": "geopotential_height_500hPa",
    "t850": "temperature_850hPa",
    "speed500": "wind_speed_500hPa",
    "dir500": "wind_direction_500hPa",
    "speed850": "wind_speed_850hPa",
    "dir850": "wind_direction_850hPa",
    "rh700": "relative_humidity_700hPa",
}

# GRIB2 inventory selectors for NOAA GFS 0.25 deg .idx byte-range reads.
GFS_IDX_FIELDS = {
    "cloud": ("TCDC", "entire atmosphere"),
    "temp": ("TMP", "2 m above ground"),
    "precip": ("APCP", "surface"),
    "pressure": ("PRMSL", "mean sea level"),
    "u": ("UGRD", "10 m above ground"),
    "v": ("VGRD", "10 m above ground"),
    "water": ("PWAT", "entire atmosphere"),
    "z500": ("HGT", "500 mb"),
    "t850": ("TMP", "850 mb"),
    "u500": ("UGRD", "500 mb"),
    "v500": ("VGRD", "500 mb"),
    "u850": ("UGRD", "850 mb"),
    "v850": ("VGRD", "850 mb"),
    "rh700": ("RH", "700 mb"),
}


def parse_gfs_idx(idx_text: str, wanted: dict[str, tuple[str, str]] = GFS_IDX_FIELDS) -> dict[str, tuple[int, int | None]]:
    """Parses a NOAA GFS .idx inventory into {name: (start_byte, end_byte_inclusive_or_None)}."""
    entries = []
    for line in idx_text.splitlines():
        parts = line.strip().split(":")
        if len(parts) >= 5 and parts[1].isdigit():
            entries.append((int(parts[1]), parts[3], parts[4]))
    ranges: dict[str, tuple[int, int | None]] = {}
    for i, (offset, var, level) in enumerate(entries):
        end = entries[i + 1][0] - 1 if i + 1 < len(entries) else None
        for name, (w_var, w_level) in wanted.items():
            if name not in ranges and var == w_var and level.startswith(w_level):
                ranges[name] = (offset, end)
    return ranges


def gfs_idx_url(day_yyyymmdd: str, cycle_hh: str, fhr: int = 0) -> str:
    return f"{GFS_S3}/gfs.{day_yyyymmdd}/{cycle_hh}/atmos/gfs.t{cycle_hh}z.pgrb2.0p25.f{fhr:03d}.idx"


def latest_gfs_cycle(now_utc: datetime | None = None, timeout: int = 10) -> tuple[str, str] | None:
    """Finds the newest available GFS 0.25 deg cycle on public AWS S3 by probing .idx files."""
    now = now_utc or datetime.now(timezone.utc)
    # GFS analysis publishes ~3.5 h after cycle time; walk backwards through 6h cycles over the last 36 h.
    base = now.replace(minute=0, second=0, microsecond=0, hour=(now.hour // 6) * 6)
    for back in range(0, 42, 6):
        dt = base - timedelta(hours=back)
        day, cyc = dt.strftime("%Y%m%d"), f"{dt.hour:02d}"
        req = urllib.request.Request(gfs_idx_url(day, cyc, 0), method="HEAD", headers={"User-Agent": "ascii-earth-forecast"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    return day, cyc
        except Exception:
            continue
    return None


def fetch_hrdps_montreal(grid_n: int = 5, span_deg: float = 0.16, forecast_days: int = 2) -> dict:
    """Fetches ECCC HRDPS 2.5 km high-res weather over Greater Montreal (free via Open-Meteo).

    Default 5x5 grid covers ~18 km x 18 km centred on Mount Royal / downtown Montreal in one single HTTP call.
    """
    c_lat, c_lon = 45.5045, -73.5735
    lats = np.linspace(c_lat - span_deg / 2, c_lat + span_deg / 2, grid_n)
    lons = np.linspace(c_lon - span_deg / 2 / np.cos(np.radians(c_lat)),
                       c_lon + span_deg / 2 / np.cos(np.radians(c_lat)), grid_n)
    glat, glon = np.meshgrid(lats, lons, indexing="ij")
    query = {
        "latitude": ",".join(f"{v:.4f}" for v in glat.ravel()),
        "longitude": ",".join(f"{v:.4f}" for v in glon.ravel()),
        "hourly": "temperature_2m,cloud_cover,precipitation,snowfall,wind_speed_10m,wind_direction_10m,pressure_msl",
        "models": "gem_hrdps_continental",
        "wind_speed_unit": "ms",
        "forecast_days": forecast_days,
        "timezone": "UTC",
    }
    url = f"{OPEN_METEO_FORECAST}?{urllib.parse.urlencode(query)}"
    req = urllib.request.Request(url, headers={"User-Agent": "ascii-earth-forecast"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read())
    items = payload if isinstance(payload, list) else [payload]
    hours = items[0]["hourly"]["time"]
    fields = {}
    for key in ("temperature_2m", "cloud_cover", "precipitation", "snowfall", "wind_speed_10m", "wind_direction_10m", "pressure_msl"):
        arr = np.array([p["hourly"][key] for p in items], dtype=np.float32).T.reshape(len(hours), grid_n, grid_n)
        fields[key] = arr
    return {"model": "ECCC HRDPS 2.5km", "lats": lats, "lons": lons, "hours": hours, "fields": fields}
