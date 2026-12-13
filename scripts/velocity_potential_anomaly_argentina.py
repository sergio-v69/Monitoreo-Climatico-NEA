#!/usr/bin/env python3
"""
ECMWF/Copernicus 200 hPa velocity-potential anomaly focused on Argentina.

This script computes velocity potential chi from 200 hPa winds using a
spherical-harmonic Helmholtz decomposition, builds an ERA5 climatology for the
same target calendar days, computes the anomaly, plots two maps, and reports
area-weighted statistics for Argentina.

Requirements:
  - ECMWF Open Data is anonymous.
  - CDS requires ~/.cdsapirc or CDSAPI_URL/CDSAPI_KEY.
  - windspharm is easiest from conda-forge because it depends on SPHEREPACK.
"""

from __future__ import annotations

import argparse
import calendar
import json
import math
import sqlite3
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cdsapi
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from cartopy import crs as ccrs
from cartopy import feature as cfeature
from cartopy.io import shapereader
from ecmwf.opendata import Client as OpenDataClient
from matplotlib.colors import TwoSlopeNorm
from scipy.fft import dst, idst
from shapely.geometry import Point
from shapely.ops import unary_union
from shapely.prepared import prep

try:
    from windspharm.xarray import VectorWind
except ImportError:
    VectorWind = None


EARTH_RADIUS_M = 6_371_200.0
PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_DB = PROJECT_ROOT / "database" / "vp200_local.sqlite"


@dataclass(frozen=True)
class Config:
    init: datetime
    target_start: datetime
    target_end: datetime
    aggregation: str
    forecast_source: str
    clim_start_year: int
    clim_end_year: int
    workdir: Path
    opendata_source: str
    use_ensemble: bool
    max_members: int
    seasonal_originating_centre: str
    seasonal_system: str
    allow_fallback_solver: bool


def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description="Map ECMWF 200 hPa velocity-potential anomaly focused on Argentina."
    )
    parser.add_argument("--init", required=True, help="Forecast initialization, e.g. 2026-08-22T00:00:00Z")
    parser.add_argument("--target-start", required=True, help="Valid period start, e.g. 2026-08-22")
    parser.add_argument("--target-end", required=True, help="Valid period end, e.g. 2026-09-05")
    parser.add_argument("--aggregation", default="weekly", choices=["weekly", "fortnightly", "monthly", "custom"])
    parser.add_argument("--forecast-source", default="opendata", choices=["opendata", "cds-seasonal"])
    parser.add_argument("--clim-start-year", type=int, default=1991)
    parser.add_argument("--clim-end-year", type=int, default=2020)
    parser.add_argument("--workdir", default="vp200_argentina_work")
    parser.add_argument("--opendata-source", default="ecmwf", choices=["ecmwf", "aws", "azure", "google"])
    parser.add_argument("--deterministic", action="store_true", help="Use IFS open-data control forecast instead of ENS perturbations.")
    parser.add_argument("--max-members", type=int, default=50, help="Maximum perturbation members to request for ENS.")
    parser.add_argument(
        "--allow-fallback-solver",
        action="store_true",
        help="Allow the approximate finite-difference Poisson solver if windspharm/SPHEREPACK is unavailable.",
    )
    parser.add_argument("--seasonal-originating-centre", default="ecmwf")
    parser.add_argument(
        "--seasonal-system",
        default="51",
        help="ECMWF seasonal system code shown by the CDS form. Check the CDS download form for current values.",
    )
    args = parser.parse_args()

    init = parse_datetime(args.init)
    target_start = parse_datetime(args.target_start)
    target_end = parse_datetime(args.target_end)
    if len(args.target_end) == 10:
        target_end = target_end + timedelta(hours=23, minutes=59, seconds=59)
    return Config(
        init=init,
        target_start=target_start,
        target_end=target_end,
        aggregation=args.aggregation,
        forecast_source=args.forecast_source,
        clim_start_year=args.clim_start_year,
        clim_end_year=args.clim_end_year,
        workdir=Path(args.workdir).resolve(),
        opendata_source=args.opendata_source,
        use_ensemble=not args.deterministic,
        max_members=args.max_members,
        seasonal_originating_centre=args.seasonal_originating_centre,
        seasonal_system=args.seasonal_system,
        allow_fallback_solver=args.allow_fallback_solver,
    )


def parse_datetime(value: str) -> datetime:
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def has_cds_credentials() -> bool:
    if os.environ.get("CDSAPI_URL") and os.environ.get("CDSAPI_KEY"):
        return True
    dotrc = Path.home() / ".cdsapirc"
    if not dotrc.exists():
        return False
    text = dotrc.read_text(encoding="utf-8", errors="ignore")
    return "url:" in text and "key:" in text


def validate_runtime_prerequisites(cfg: Config) -> None:
    if not has_cds_credentials():
        raise RuntimeError(
            "Faltan credenciales CDS para descargar ERA5. Configura "
            f"{Path.home() / '.cdsapirc'} con url y key antes de correr la anomalia completa."
        )


def forecast_steps_hours(cfg: Config) -> list[int]:
    start_h = math.floor((cfg.target_start - cfg.init).total_seconds() / 3600)
    end_h = math.ceil((cfg.target_end - cfg.init).total_seconds() / 3600)
    if end_h < 0:
        raise ValueError("Target period ends before forecast initialization.")

    max_h = 360 if cfg.init.hour in (0, 12) else 144
    if start_h > max_h:
        raise ValueError(
            f"Target period starts at +{start_h} h, beyond ECMWF Open Data limit +{max_h} h."
        )
    if end_h > max_h:
        print(
            f"WARNING: requested period reaches +{end_h} h, but this open-data run ends at +{max_h} h. "
            "The script will use only available steps."
        )
        end_h = max_h

    steps = []
    for h in range(max(0, start_h), end_h + 1):
        if cfg.init.hour in (0, 12):
            if h <= 144 and h % 3 == 0:
                steps.append(h)
            elif h > 144 and h % 6 == 0:
                steps.append(h)
        elif h <= 144 and h % 3 == 0:
            steps.append(h)
    if not steps:
        raise ValueError("No valid ECMWF Open Data steps overlap the requested period.")
    return steps


def forecast_valid_hours(cfg: Config, steps: list[int]) -> list[str]:
    hours = sorted({(cfg.init + timedelta(hours=h)).hour for h in steps})
    return [f"{h:02d}:00" for h in hours]


def download_forecast(cfg: Config, steps: list[int]) -> Path:
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    target = cfg.workdir / "ecmwf_open_data_200hpa_uv.grib2"
    if target.exists() and target.stat().st_size > 0:
        return target

    client = OpenDataClient(source=cfg.opendata_source)
    request = {
        "date": cfg.init.strftime("%Y%m%d"),
        "time": cfg.init.strftime("%H"),
        "levtype": "pl",
        "levelist": 200,
        "param": ["u", "v"],
        "step": steps,
        "target": str(target),
    }
    if cfg.use_ensemble:
        request.update({"stream": "enfo", "type": "pf", "number": list(range(1, cfg.max_members + 1))})
    else:
        request.update({"stream": "oper", "type": "fc"})

    print("Downloading ECMWF Open Data forecast:")
    print(json.dumps({k: str(v) for k, v in request.items() if k != "target"}, indent=2))
    client.retrieve(**request)
    return target


def seasonal_leadtime_hours(cfg: Config) -> list[int]:
    if cfg.init.hour != 0:
        raise ValueError("C3S seasonal forecasts should be requested with a 00 UTC initialization.")
    start_h = math.ceil((cfg.target_start - cfg.init).total_seconds() / 3600)
    end_h = math.floor((cfg.target_end - cfg.init).total_seconds() / 3600)
    if start_h < 12:
        start_h = 12
    if end_h < start_h:
        raise ValueError("Target period is outside the seasonal lead-time range implied by --init.")
    return [h for h in range(start_h, end_h + 1, 12) if h % 12 == 0]


def download_cds_seasonal_forecast(cfg: Config, leadtimes: list[int]) -> Path:
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    target = cfg.workdir / "cds_seasonal_200hpa_uv.grib"
    if target.exists() and target.stat().st_size > 0:
        return target

    request = {
        "originating_centre": cfg.seasonal_originating_centre,
        "system": cfg.seasonal_system,
        "variable": ["u_component_of_wind", "v_component_of_wind"],
        "pressure_level": ["200"],
        "year": [f"{cfg.init.year:04d}"],
        "month": [f"{cfg.init.month:02d}"],
        "day": [f"{cfg.init.day:02d}"],
        "leadtime_hour": [str(h) for h in leadtimes],
        "data_format": "grib",
    }
    print("Downloading C3S seasonal pressure-level forecast:")
    print(json.dumps(request, indent=2))
    cdsapi.Client().retrieve("seasonal-original-pressure-levels", request, str(target))
    return target


def climatology_dates_for_year(target_start: datetime, target_end: datetime, year: int) -> list[datetime]:
    days = pd.date_range(target_start.date(), target_end.date(), freq="D")
    out: list[datetime] = []
    for day in days:
        month = day.month
        dom = day.day
        if month == 2 and dom == 29 and not calendar.isleap(year):
            dom = 28
        out.append(datetime(year, month, dom, tzinfo=timezone.utc))
    return out


def init_local_database(db_path: Path = LOCAL_DB) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS historical_era5_files (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset TEXT NOT NULL,
            variable_set TEXT NOT NULL,
            pressure_level INTEGER NOT NULL,
            year INTEGER NOT NULL,
            month INTEGER NOT NULL,
            days_json TEXT NOT NULL,
            hours_json TEXT NOT NULL,
            path TEXT NOT NULL,
            file_size INTEGER,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(dataset, variable_set, pressure_level, year, month, days_json, hours_json)
        )
        """
    )
    conn.commit()
    return conn


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def historical_cache_key(year: int, month: int, days: list[int], hours: list[str]) -> tuple:
    return (
        "reanalysis-era5-pressure-levels",
        "u_component_of_wind,v_component_of_wind",
        200,
        year,
        month,
        json.dumps(days, separators=(",", ":")),
        json.dumps(hours, separators=(",", ":")),
    )


def cached_historical_file(conn: sqlite3.Connection, target: Path, year: int, month: int, days: list[int], hours: list[str]) -> bool:
    key = historical_cache_key(year, month, days, hours)
    row = conn.execute(
        """
        SELECT path, file_size, status
        FROM historical_era5_files
        WHERE dataset = ? AND variable_set = ? AND pressure_level = ?
          AND year = ? AND month = ? AND days_json = ? AND hours_json = ?
        """,
        key,
    ).fetchone()
    if row is None:
        return False
    cached_path = PROJECT_ROOT / row[0]
    if row[2] != "ready" or not cached_path.exists() or cached_path.stat().st_size <= 0:
        return False
    if cached_path.resolve() != target.resolve():
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(cached_path.read_bytes())
    return target.exists() and target.stat().st_size > 0


def record_historical_file(
    conn: sqlite3.Connection,
    target: Path,
    year: int,
    month: int,
    days: list[int],
    hours: list[str],
    status: str,
) -> None:
    key = historical_cache_key(year, month, days, hours)
    rel_path = str(target.relative_to(PROJECT_ROOT)).replace("\\", "/") if target.is_relative_to(PROJECT_ROOT) else str(target)
    file_size = target.stat().st_size if target.exists() else None
    now = utc_now_iso()
    conn.execute(
        """
        INSERT INTO historical_era5_files (
            dataset, variable_set, pressure_level, year, month, days_json, hours_json,
            path, file_size, status, created_at, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(dataset, variable_set, pressure_level, year, month, days_json, hours_json)
        DO UPDATE SET
            path = excluded.path,
            file_size = excluded.file_size,
            status = excluded.status,
            updated_at = excluded.updated_at
        """,
        (*key, rel_path, file_size, status, now, now),
    )
    conn.commit()


def download_era5_climatology(cfg: Config, clim_hours: list[str]) -> list[Path]:
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    conn = init_local_database()
    files: list[Path] = []

    try:
        for year in range(cfg.clim_start_year, cfg.clim_end_year + 1):
            year_days = climatology_dates_for_year(cfg.target_start, cfg.target_end, year)
            by_month: dict[int, list[int]] = {}
            for day in year_days:
                by_month.setdefault(day.month, []).append(day.day)
            for month, days in by_month.items():
                unique_days = sorted(set(days))
                target = PROJECT_ROOT / "database" / "era5" / f"era5_200hpa_uv_{year}_{month:02d}.grib"
                files.append(target)
                if target.exists() and target.stat().st_size > 0:
                    record_historical_file(conn, target, year, month, unique_days, clim_hours, "ready")
                    print(f"ERA5 cache local OK: {target.name}")
                    continue
                if cached_historical_file(conn, target, year, month, unique_days, clim_hours):
                    print(f"ERA5 registrado en base local, sin descarga: {target.name}")
                    continue
                request = {
                    "product_type": ["reanalysis"],
                    "variable": ["u_component_of_wind", "v_component_of_wind"],
                    "pressure_level": ["200"],
                    "year": [str(year)],
                    "month": [f"{month:02d}"],
                    "day": [f"{d:02d}" for d in unique_days],
                    "time": clim_hours,
                    "data_format": "grib",
                    "download_format": "unarchived",
                }
                print(f"Downloading ERA5 {year}-{month:02d} days {unique_days}")
                record_historical_file(conn, target, year, month, unique_days, clim_hours, "downloading")
                client.retrieve("reanalysis-era5-pressure-levels", request, str(target))
                record_historical_file(conn, target, year, month, unique_days, clim_hours, "ready")
    finally:
        conn.close()
    return files


def open_grib(path: Path | list[Path]) -> xr.Dataset:
    backend_kwargs = {
        "indexpath": "",
        "filter_by_keys": {"typeOfLevel": "isobaricInhPa", "level": 200},
    }
    if isinstance(path, list):
        ds = xr.open_mfdataset(
            [str(p) for p in path],
            engine="cfgrib",
            backend_kwargs=backend_kwargs,
            combine="by_coords",
        )
    else:
        ds = xr.open_dataset(str(path), engine="cfgrib", backend_kwargs=backend_kwargs)

    rename = {}
    if "latitude" in ds.coords:
        rename["latitude"] = "lat"
    if "longitude" in ds.coords:
        rename["longitude"] = "lon"
    ds = ds.rename(rename)
    ds = normalize_longitudes(ds)
    return ds


def normalize_longitudes(ds: xr.Dataset | xr.DataArray) -> xr.Dataset | xr.DataArray:
    lon = (((ds.lon + 180) % 360) - 180)
    out = ds.assign_coords(lon=lon).sortby("lon")
    return out


def add_valid_time(ds: xr.Dataset) -> xr.Dataset:
    if "valid_time" in ds.coords:
        return ds
    if "step" not in ds.coords:
        return ds
    valid_time = ds.time + ds.step
    return ds.assign_coords(valid_time=("step", valid_time.values))


def subset_forecast_period(ds: xr.Dataset, cfg: Config) -> xr.Dataset:
    ds = add_valid_time(ds)
    if "valid_time" in ds.coords and "step" in ds.dims:
        ds = ds.swap_dims({"step": "valid_time"})
    return ds.sel(valid_time=slice(np.datetime64(cfg.target_start), np.datetime64(cfg.target_end)))


def compute_velocity_potential(u: xr.DataArray, v: xr.DataArray, allow_fallback_solver: bool) -> xr.DataArray:
    if VectorWind is not None:
        # windspharm performs a spherical-harmonic Helmholtz decomposition.
        w = VectorWind(u, v, rsphere=EARTH_RADIUS_M)
        chi = w.velocitypotential()
        method = "spherical harmonic Helmholtz decomposition with windspharm/SPHEREPACK"
    else:
        if not allow_fallback_solver:
            raise RuntimeError(
                "windspharm/SPHEREPACK is required for the scientific production run. "
                "Install it from conda-forge, or rerun with --allow-fallback-solver only for technical tests."
            )
        chi = velocity_potential_fallback(u, v)
        method = "fallback finite-difference divergence plus spectral Poisson solver on regular lat-lon grid"

    chi.name = "velocity_potential"
    chi.attrs.update({"long_name": "velocity potential at 200 hPa", "units": "m2 s-1", "method": method})
    return chi


def velocity_potential_fallback(u: xr.DataArray, v: xr.DataArray) -> xr.DataArray:
    """Fallback when windspharm is unavailable.

    This keeps the run operational in constrained environments. It computes
    horizontal divergence on the sphere and solves a regular-grid Poisson
    problem with periodic longitude and Dirichlet latitude boundaries. For
    production science, install windspharm/SPHEREPACK.
    """

    def solve_one(u2d: np.ndarray, v2d: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        lat_rad = np.deg2rad(lat)
        dlat = np.abs(np.gradient(lat_rad)).mean()
        dlon = np.abs(np.gradient(np.deg2rad(lon))).mean()
        coslat = np.cos(lat_rad)
        cos_safe = np.where(np.abs(coslat) < 1e-6, np.nan, coslat)

        du_dlon = (np.roll(u2d, -1, axis=1) - np.roll(u2d, 1, axis=1)) / (2 * dlon)
        vcos = v2d * coslat[:, None]
        dvcos_dlat = np.gradient(vcos, lat_rad, axis=0, edge_order=1)
        div = (du_dlon + dvcos_dlat) / (EARTH_RADIUS_M * cos_safe[:, None])
        div = np.nan_to_num(div - np.nanmean(div), nan=0.0)

        # Interior latitude rows, periodic longitude columns.
        rhs = div[1:-1, :]
        nlat, nlon = rhs.shape
        rhs_hat = np.fft.fft(dst(rhs, type=1, axis=0, norm="ortho"), axis=1)

        k = 2 * np.pi * np.fft.fftfreq(nlon, d=dlon)
        m = np.arange(1, nlat + 1)
        lam_lat = 2 * (1 - np.cos(np.pi * m / (nlat + 1))) / dlat**2
        lam_lon = 2 * (1 - np.cos(k * dlon)) / dlon**2
        denom = (lam_lat[:, None] + lam_lon[None, :]) / EARTH_RADIUS_M**2
        sol_hat = -rhs_hat / denom
        interior = idst(np.fft.ifft(sol_hat, axis=1).real, type=1, axis=0, norm="ortho")
        out = np.zeros_like(div)
        out[1:-1, :] = interior
        out -= np.nanmean(out)
        return out

    other_dims = [dim for dim in u.dims if dim not in ("lat", "lon")]
    lat = u.lat.values
    lon = u.lon.values
    stacked = xr.apply_ufunc(
        solve_one,
        u,
        v,
        input_core_dims=[["lat", "lon"], ["lat", "lon"]],
        output_core_dims=[["lat", "lon"]],
        kwargs={"lat": lat, "lon": lon},
        vectorize=True,
        dask="allowed",
        output_dtypes=[float],
    )
    return stacked.transpose(*other_dims, "lat", "lon")


def temporal_and_member_mean_chi(
    ds: xr.Dataset,
    is_forecast: bool,
    allow_fallback_solver: bool,
) -> tuple[xr.DataArray, xr.DataArray | None]:
    if "u" not in ds or "v" not in ds:
        raise ValueError("Dataset must contain u and v wind components.")
    chi = compute_velocity_potential(ds["u"], ds["v"], allow_fallback_solver)

    time_dim = "valid_time" if is_forecast and "valid_time" in chi.dims else "time"
    method = chi.attrs.get("method", "chi computed from u/v")
    chi_time_mean = chi.mean(time_dim, skipna=True, keep_attrs=True)
    spread = None
    if "number" in chi_time_mean.dims:
        spread = chi_time_mean.std("number", skipna=True)
        chi_mean = chi_time_mean.mean("number", skipna=True, keep_attrs=True)
    else:
        chi_mean = chi_time_mean
    chi_mean.attrs["method"] = method
    return chi_mean, spread


def build_climatology(
    era5_files: list[Path],
    fc_grid: xr.DataArray,
    allow_fallback_solver: bool,
) -> xr.DataArray:
    ds = open_grib(era5_files)
    chi = compute_velocity_potential(ds["u"], ds["v"], allow_fallback_solver)
    clim = chi.mean("time", skipna=True, keep_attrs=True)
    clim = clim.interp(lat=fc_grid.lat, lon=fc_grid.lon)
    clim.name = "velocity_potential_climatology"
    return clim


def get_argentina_geometry():
    shp = shapereader.natural_earth(
        resolution="50m", category="cultural", name="admin_0_countries"
    )
    geoms = []
    for rec in shapereader.Reader(shp).records():
        attrs = rec.attributes
        if attrs.get("ADMIN") == "Argentina" or attrs.get("NAME_LONG") == "Argentina":
            geoms.append(rec.geometry)
    if not geoms:
        raise RuntimeError("Argentina geometry not found in Natural Earth admin_0_countries.")
    return unary_union(geoms)


def country_mask(field: xr.DataArray, geometry) -> xr.DataArray:
    geom = prep(geometry)
    lon2d, lat2d = np.meshgrid(field.lon.values, field.lat.values)
    flat = [geom.contains(Point(x, y)) or geom.touches(Point(x, y)) for x, y in zip(lon2d.ravel(), lat2d.ravel())]
    mask = np.asarray(flat, dtype=bool).reshape(lon2d.shape)
    return xr.DataArray(mask, coords={"lat": field.lat, "lon": field.lon}, dims=("lat", "lon"))


def argentina_stats(anom: xr.DataArray, geometry) -> dict[str, float]:
    mask = country_mask(anom, geometry)
    vals = anom.where(mask)
    weights = xr.DataArray(np.cos(np.deg2rad(anom.lat)), coords={"lat": anom.lat}, dims=("lat",)).where(mask)
    total_w = weights.where(mask).sum()
    pos_w = weights.where(vals > 0).sum()
    neg_w = weights.where(vals < 0).sum()
    return {
        "Anomalia media (10^6 m2 s-1)": float((vals / 1e6).weighted(weights).mean().values),
        "Minimo (10^6 m2 s-1)": float((vals / 1e6).min(skipna=True).values),
        "Maximo (10^6 m2 s-1)": float((vals / 1e6).max(skipna=True).values),
        "P10 (10^6 m2 s-1)": float((vals / 1e6).quantile(0.10, skipna=True).values),
        "P90 (10^6 m2 s-1)": float((vals / 1e6).quantile(0.90, skipna=True).values),
        "% territorio positivo": float((100 * pos_w / total_w).values),
        "% territorio negativo": float((100 * neg_w / total_w).values),
    }


def symmetric_levels(field_scaled: xr.DataArray) -> np.ndarray:
    finite = np.asarray(field_scaled.values)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise ValueError("No finite anomaly values to plot.")
    lim = float(np.nanpercentile(np.abs(finite), 98))
    lim = max(1.0, math.ceil(lim * 2) / 2)
    return np.linspace(-lim, lim, 17)


def plot_map(
    anom: xr.DataArray,
    geometry,
    extent: tuple[float, float, float, float],
    title: str,
    subtitle: str,
    output: Path,
) -> None:
    data = anom / 1e6
    levels = symmetric_levels(data)
    norm = TwoSlopeNorm(vmin=levels[0], vcenter=0.0, vmax=levels[-1])

    fig = plt.figure(figsize=(13, 7), constrained_layout=True)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    cf = ax.contourf(
        data.lon,
        data.lat,
        data,
        levels=levels,
        cmap="BrBG_r",
        norm=norm,
        extend="both",
        transform=ccrs.PlateCarree(),
    )
    contour_lines = ax.contour(
        data.lon,
        data.lat,
        data,
        levels=levels,
        colors="black",
        linewidths=0.45,
        alpha=0.6,
        transform=ccrs.PlateCarree(),
    )
    ax.clabel(contour_lines, inline=True, fontsize=7, fmt="%.1f")
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.8)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.6)
    ax.add_geometries(
        [geometry],
        crs=ccrs.PlateCarree(),
        facecolor="none",
        edgecolor="black",
        linewidth=2.2,
        zorder=6,
    )
    gl = ax.gridlines(draw_labels=True, linewidth=0.35, linestyle="--", alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False
    ax.set_title(title, loc="left", fontsize=14, weight="bold")
    ax.set_title(subtitle, loc="right", fontsize=10)
    cbar = fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.86)
    cbar.set_label("Velocity potential anomaly at 200 hPa (10^6 m2 s-1)")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_context_map(
    anom: xr.DataArray,
    geometry,
    title: str,
    subtitle: str,
    output: Path,
) -> None:
    data = anom / 1e6
    levels = symmetric_levels(data)
    norm = TwoSlopeNorm(vmin=levels[0], vcenter=0.0, vmax=levels[-1])

    fig = plt.figure(figsize=(15, 7), constrained_layout=True)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    ax.set_extent((-180, -20, -60, 30), crs=ccrs.PlateCarree())
    cf = ax.contourf(
        data.lon,
        data.lat,
        data,
        levels=levels,
        cmap="BrBG_r",
        norm=norm,
        extend="both",
        transform=ccrs.PlateCarree(),
    )
    contour_lines = ax.contour(
        data.lon,
        data.lat,
        data,
        levels=levels,
        colors="black",
        linewidths=0.45,
        alpha=0.6,
        transform=ccrs.PlateCarree(),
    )
    ax.clabel(contour_lines, inline=True, fontsize=7, fmt="%.1f")
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="none", edgecolor="none", zorder=4)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=1.0, zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.65, zorder=5)
    ax.add_geometries(
        [geometry],
        crs=ccrs.PlateCarree(),
        facecolor="none",
        edgecolor="black",
        linewidth=2.2,
        zorder=6,
    )
    nino34_lon = [-170, -120, -120, -170, -170]
    nino34_lat = [-5, -5, 5, 5, -5]
    ax.plot(
        nino34_lon,
        nino34_lat,
        color="#7c2d12",
        linewidth=2.0,
        linestyle="--",
        transform=ccrs.PlateCarree(),
        zorder=7,
    )
    ax.text(
        -145,
        7,
        "Nino 3.4",
        color="#7c2d12",
        fontsize=10,
        weight="bold",
        ha="center",
        transform=ccrs.PlateCarree(),
        zorder=7,
    )
    gl = ax.gridlines(draw_labels=True, linewidth=0.35, linestyle="--", alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False
    ax.set_title(title, loc="left", fontsize=14, weight="bold")
    ax.set_title(subtitle, loc="right", fontsize=10)
    cbar = fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.86)
    cbar.set_label("Velocity potential anomaly at 200 hPa (10^6 m2 s-1)")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def validate_inputs_outputs(fc: xr.Dataset, anom: xr.DataArray) -> None:
    if not np.all(np.diff(anom.lon.values) > 0):
        raise ValueError("Longitude is not sorted ascending.")
    if float(anom.lon.min()) < -180.001 or float(anom.lon.max()) > 180.001:
        raise ValueError("Longitude normalization failed.")
    if "isobaricInhPa" in fc.coords and int(fc.isobaricInhPa.values) != 200:
        raise ValueError("Forecast file is not at 200 hPa.")
    if not np.isfinite(anom.values).any():
        raise ValueError("Anomaly field has no finite values.")
    if abs(float((anom / 1e6).mean(skipna=True).values)) > 100:
        raise ValueError("Unexpected magnitude. Check units and chi calculation.")


def main() -> None:
    cfg = parse_args()
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    validate_runtime_prerequisites(cfg)

    if cfg.forecast_source == "opendata":
        steps = forecast_steps_hours(cfg)
        fc_file = download_forecast(cfg, steps)
        clim_hours = forecast_valid_hours(cfg, steps)
        leadtimes_for_meta = steps
    else:
        steps = seasonal_leadtime_hours(cfg)
        fc_file = download_cds_seasonal_forecast(cfg, steps)
        clim_hours = forecast_valid_hours(cfg, steps)
        leadtimes_for_meta = steps

    era5_files = download_era5_climatology(cfg, clim_hours)

    fc = subset_forecast_period(open_grib(fc_file), cfg)
    fc_chi_mean, fc_spread = temporal_and_member_mean_chi(
        fc,
        is_forecast=True,
        allow_fallback_solver=cfg.allow_fallback_solver,
    )
    clim = build_climatology(era5_files, fc_chi_mean, cfg.allow_fallback_solver)
    anom = (fc_chi_mean - clim).rename("velocity_potential_anomaly")
    anom.attrs["units"] = "m2 s-1"
    validate_inputs_outputs(fc, anom)

    argentina = get_argentina_geometry()
    stats = argentina_stats(anom, argentina)

    stats_path = cfg.workdir / "argentina_velocity_potential_anomaly_stats.csv"
    pd.DataFrame({"Indicador": list(stats.keys()), "Resultado": list(stats.values())}).to_csv(
        stats_path, index=False
    )
    print("\nArgentina statistics")
    print(pd.DataFrame({"Indicador": list(stats.keys()), "Resultado": list(stats.values())}).to_string(index=False))

    meta = {
        "init_utc": cfg.init.isoformat(),
        "target_start_utc": cfg.target_start.isoformat(),
        "target_end_utc": cfg.target_end.isoformat(),
        "aggregation": cfg.aggregation,
        "forecast_steps_hours_used": leadtimes_for_meta,
        "forecast_source": "ECMWF Open Data" if cfg.forecast_source == "opendata" else "C3S seasonal-original-pressure-levels",
        "climatology_source": "ERA5 CDS reanalysis-era5-pressure-levels",
        "climatology_years": [cfg.clim_start_year, cfg.clim_end_year],
        "method": fc_chi_mean.attrs.get("method", "chi computed from u/v"),
        "fallback_solver_allowed": cfg.allow_fallback_solver,
    }
    (cfg.workdir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    common_title = "ECMWF 200 hPa Velocity Potential Anomaly"
    subtitle = f"Init {cfg.init:%Y-%m-%d %HZ} | valid {cfg.target_start:%Y-%m-%d} to {cfg.target_end:%Y-%m-%d}"
    plot_context_map(
        anom,
        argentina,
        title=common_title,
        subtitle=subtitle,
        output=cfg.workdir / "velocity_potential_anomaly_200hPa_south_america_context.png",
    )
    plot_map(
        anom,
        argentina,
        extent=(-76, -50, -58, -20),
        title=common_title + " - Argentina",
        subtitle=subtitle,
        output=cfg.workdir / "velocity_potential_anomaly_200hPa_argentina.png",
    )
    if fc_spread is not None:
        (fc_spread / 1e6).to_netcdf(cfg.workdir / "ensemble_spread_chi_200hpa_10e6.nc")
    anom.to_netcdf(cfg.workdir / "velocity_potential_anomaly_200hpa.nc")
    print(f"\nOutputs written to: {cfg.workdir}")


if __name__ == "__main__":
    main()
