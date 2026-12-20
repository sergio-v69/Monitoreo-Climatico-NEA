#!/usr/bin/env python3
"""Generate the stable South America/Pacific VP200 context map.

The script prefers an already computed anomaly NetCDF. If ERA5/CDS climatology
is not available yet, it uses the latest real ECMWF Open Data GRIB found under
work/ and plots forecast velocity potential derived from 200 hPa u/v winds.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from cartopy.io import shapereader
from ecmwf.opendata import Client as OpenDataClient
from matplotlib.colors import TwoSlopeNorm
from scipy.fft import dst, idst
from shapely.ops import unary_union

try:
    from windspharm.xarray import VectorWind
except ImportError:
    VectorWind = None


EARTH_RADIUS_M = 6_371_200.0
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "public" / "maps" / "vp200_south_america_latest.png"
DEFAULT_METADATA_OUTPUT = ROOT / "public" / "maps" / "vp200_south_america_latest.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate South America/Pacific VP200 context map")
    parser.add_argument("--root", default=str(ROOT), help="Project root")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output PNG path")
    parser.add_argument("--source-file", default="", help="Optional GRIB/NetCDF source file")
    parser.add_argument("--metadata-output", default=str(DEFAULT_METADATA_OUTPUT), help="Output JSON metadata path")
    parser.add_argument("--download-latest", action="store_true", help="Try to download a fresh ECMWF Open Data GRIB before plotting")
    parser.add_argument("--opendata-source", default="google", choices=["ecmwf", "aws", "azure", "google"])
    parser.add_argument("--init", default="", help="Forecast initialization. Defaults to today's 00 UTC run.")
    return parser.parse_args()


def parse_datetime(value: str) -> datetime:
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def default_init() -> datetime:
    now = datetime.now(timezone.utc)
    return now.replace(hour=0, minute=0, second=0, microsecond=0)


def download_latest_forecast(root: Path, source: str, init_arg: str) -> Path:
    init = parse_datetime(init_arg) if init_arg else default_init()
    target = root / "work" / "south_america_context_latest" / "ecmwf_open_data_200hpa_uv.grib2"
    temp_target = target.with_suffix(target.suffix + ".tmp")
    target.parent.mkdir(parents=True, exist_ok=True)
    if temp_target.exists():
        temp_target.unlink()
    steps = list(range(24, 49, 3))
    request = {
        "date": init.strftime("%Y%m%d"),
        "time": init.strftime("%H"),
        "levtype": "pl",
        "levelist": 200,
        "param": ["u", "v"],
        "step": steps,
        "stream": "oper",
        "type": "fc",
        "target": str(temp_target),
    }
    print(f"Descargando ECMWF Open Data desde {source}: init {init:%Y-%m-%d %HZ}, pasos +24 a +48 h")
    OpenDataClient(source=source).retrieve(**request)
    temp_target.replace(target)
    return target


def normalize_longitudes(ds: xr.Dataset | xr.DataArray) -> xr.Dataset | xr.DataArray:
    lon_name = "longitude" if "longitude" in ds.coords else "lon"
    lon = (((ds[lon_name] + 180) % 360) - 180)
    return ds.assign_coords({lon_name: lon}).sortby(lon_name)


def standardize_lat_lon(ds: xr.Dataset | xr.DataArray) -> xr.Dataset | xr.DataArray:
    rename = {}
    if "latitude" in ds.coords:
        rename["latitude"] = "lat"
    if "longitude" in ds.coords:
        rename["longitude"] = "lon"
    return ds.rename(rename)


def latest_source_file(root: Path) -> Path:
    anomaly_files = sorted(
        root.glob("work/**/velocity_potential_anomaly_200hpa.nc"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    if anomaly_files:
        return anomaly_files[0]

    grib_files = sorted(
        [
            *root.glob("work/south_america_context_latest/*.grib"),
            *root.glob("work/south_america_context_latest/*.grib2"),
        ],
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    if grib_files:
        return grib_files[0]

    raise FileNotFoundError("No se encontro ningun GRIB/NetCDF valido en work/.")


def add_valid_time(ds: xr.Dataset) -> xr.Dataset:
    if "valid_time" in ds.coords or "step" not in ds.coords:
        return ds
    valid_time = ds.time + ds.step
    return ds.assign_coords(valid_time=("step", valid_time.values))


def open_grib(path: Path) -> xr.Dataset:
    ds = xr.open_dataset(
        str(path),
        engine="cfgrib",
        backend_kwargs={
            "indexpath": "",
            "filter_by_keys": {"typeOfLevel": "isobaricInhPa", "level": 200},
        },
    )
    ds = standardize_lat_lon(normalize_longitudes(ds))
    return add_valid_time(ds)


def solve_velocity_potential_fallback(u: xr.DataArray, v: xr.DataArray) -> xr.DataArray:
    lat = u.lat.values
    lon = u.lon.values
    u2d = np.asarray(u.values, dtype=float)
    v2d = np.asarray(v.values, dtype=float)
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
    return xr.DataArray(out, coords={"lat": u.lat, "lon": u.lon}, dims=("lat", "lon"), name="velocity_potential")


def compute_velocity_potential(u: xr.DataArray, v: xr.DataArray) -> tuple[xr.DataArray, str]:
    if VectorWind is not None:
        w = VectorWind(u, v, rsphere=EARTH_RADIUS_M)
        chi = w.velocitypotential()
        chi.name = "velocity_potential"
        return chi, "windspharm/SPHEREPACK"
    return solve_velocity_potential_fallback(u, v), "fallback finite-difference Poisson solver"


def field_from_source(path: Path) -> tuple[xr.DataArray, dict]:
    if path.suffix.lower() == ".nc":
        ds = xr.open_dataset(path)
        var_name = "velocity_potential_anomaly" if "velocity_potential_anomaly" in ds else next(iter(ds.data_vars))
        field = standardize_lat_lon(normalize_longitudes(ds[var_name])).squeeze()
        return field, {
            "kind": "anomaly",
            "title": "Anomalia de potencial de velocidad pronosticada",
            "source": "ECMWF Open Data + ERA5/CDS",
            "method": "anomalia ya calculada",
            "init": "",
            "valid": "",
            "source_file": str(path),
        }

    ds = open_grib(path)
    if "u" not in ds or "v" not in ds:
        raise ValueError(f"El GRIB no contiene u/v en 200 hPa: {path}")

    u = ds["u"].mean("step", skipna=True) if "step" in ds["u"].dims else ds["u"].squeeze()
    v = ds["v"].mean("step", skipna=True) if "step" in ds["v"].dims else ds["v"].squeeze()
    chi, method = compute_velocity_potential(u, v)
    init = str(ds.time.values)[:16] if "time" in ds.coords else ""
    if "valid_time" in ds.coords:
        valid_values = ds.valid_time.values
        valid = f"{str(valid_values[0])[:16]} a {str(valid_values[-1])[:16]}"
    else:
        valid = ""
    return chi, {
        "kind": "forecast",
        "title": "Potencial de velocidad pronosticado",
        "source": "ECMWF Open Data",
        "method": method,
        "init": init,
        "valid": valid,
        "source_file": str(path),
    }


def write_metadata(path: Path, metadata: dict, output: Path) -> None:
    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "image": "/public/maps/vp200_south_america_latest.png",
        "product": metadata["title"],
        "source": metadata["source"],
        "init": metadata.get("init") or None,
        "valid": metadata.get("valid") or None,
        "method": metadata.get("method") or None,
        "kind": metadata.get("kind"),
        "sourceFile": metadata.get("source_file"),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def argentina_geometry():
    shp = shapereader.natural_earth(resolution="50m", category="cultural", name="admin_0_countries")
    geoms = []
    for rec in shapereader.Reader(shp).records():
        attrs = rec.attributes
        if attrs.get("ADMIN") == "Argentina" or attrs.get("NAME_LONG") == "Argentina":
            geoms.append(rec.geometry)
    if not geoms:
        raise RuntimeError("No se encontro Argentina en Natural Earth.")
    return unary_union(geoms)


def symmetric_levels(data: xr.DataArray) -> np.ndarray:
    finite = np.asarray(data.values)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise ValueError("El campo no tiene valores finitos.")
    lim = float(np.nanpercentile(np.abs(finite), 98))
    lim = max(1.0, math.ceil(lim * 2) / 2)
    return np.linspace(-lim, lim, 17)


def draw_nino_box(ax, lon_min: float, lon_max: float, lat_min: float, lat_max: float, label: str) -> None:
    xs = [lon_min, lon_max, lon_max, lon_min, lon_min]
    ys = [lat_min, lat_min, lat_max, lat_max, lat_min]
    ax.plot(xs, ys, color="#7c2d12", linewidth=1.7, linestyle="--", transform=ccrs.PlateCarree(), zorder=8)
    ax.text((lon_min + lon_max) / 2, lat_max + 1.2, label, color="#7c2d12", fontsize=8.5, weight="bold", ha="center", transform=ccrs.PlateCarree(), zorder=8)


def plot(field: xr.DataArray, metadata: dict, output: Path) -> None:
    field = standardize_lat_lon(normalize_longitudes(field))
    data = field.sel(lon=slice(-180, -30), lat=slice(30, -60)) / 1e6
    levels = symmetric_levels(data)
    norm = TwoSlopeNorm(vmin=levels[0], vcenter=0.0, vmax=levels[-1])

    fig = plt.figure(figsize=(15.8, 8.6))
    ax = fig.add_axes([0.045, 0.19, 0.91, 0.70], projection=ccrs.PlateCarree())
    ax.set_extent((-180, -30, -60, 30), crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#edf5f6", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f7f4ea", alpha=0.28, zorder=0.5)
    cf = ax.contourf(
        data.lon,
        data.lat,
        data,
        levels=levels,
        cmap="BrBG_r",
        norm=norm,
        extend="both",
        transform=ccrs.PlateCarree(),
        zorder=2,
    )
    cs = ax.contour(
        data.lon,
        data.lat,
        data,
        levels=levels,
        colors="#1f2933",
        linewidths=0.45,
        alpha=0.70,
        transform=ccrs.PlateCarree(),
        zorder=3,
    )
    ax.clabel(cs, inline=True, fontsize=7, fmt="%.1f")

    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.75, edgecolor="#172526", alpha=0.82, zorder=4)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.45, edgecolor="#36494a", alpha=0.72, zorder=4)
    ax.add_geometries([argentina_geometry()], ccrs.PlateCarree(), facecolor="none", edgecolor="black", linewidth=2.2, zorder=7)

    draw_nino_box(ax, -170, -120, -5, 5, "Niño 3.4")
    draw_nino_box(ax, -160, -150, -5, 5, "Niño 4")
    draw_nino_box(ax, -150, -90, -5, 5, "Niño 3")
    draw_nino_box(ax, -90, -80, -10, 0, "Niño 1+2")

    gl = ax.gridlines(draw_labels=True, linewidth=0.35, linestyle="--", color="#6b7f82", alpha=0.55)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 9, "color": "#425557"}
    gl.ylabel_style = {"size": 9, "color": "#425557"}

    product = metadata["title"]
    ax.set_title(f"VP200 200 hPa - {product}", loc="left", fontsize=15, weight="bold")
    ax.set_title(f"Fuente: {metadata['source']}", loc="right", fontsize=10, color="#44585a")
    fig.text(
        0.046,
        0.132,
        f"Init: {metadata.get('init') or 'no disponible'} | Validez: {metadata.get('valid') or 'no disponible'} | Metodo: {metadata.get('method')}",
        fontsize=10,
        color="#33484a",
    )
    fig.text(
        0.046,
        0.105,
        "Sin climatologia ERA5/CDS disponible: este producto se rotula como potencial de velocidad pronosticado, no anomalia.",
        fontsize=9.5,
        color="#7c2d12" if metadata["kind"] == "forecast" else "#33484a",
    )
    cax = fig.add_axes([0.16, 0.062, 0.68, 0.032])
    cbar = fig.colorbar(cf, cax=cax, orientation="horizontal")
    cbar.set_label("Potencial de velocidad en 200 hPa (10^6 m2 s-1)")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"Mapa generado: {output}")
    print(f"Fuente usada: {metadata['source_file']}")


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    output = Path(args.output).resolve()
    metadata_output = Path(args.metadata_output).resolve()
    if args.download_latest:
        try:
            source = download_latest_forecast(root, args.opendata_source, args.init)
        except Exception as exc:
            print(f"WARNING: no se pudo descargar un GRIB nuevo ({exc}). Uso el ultimo archivo valido en work/.")
            source = Path(args.source_file).resolve() if args.source_file else latest_source_file(root)
    else:
        source = Path(args.source_file).resolve() if args.source_file else latest_source_file(root)
    field, metadata = field_from_source(source)
    plot(field, metadata, output)
    write_metadata(source, metadata, metadata_output)


if __name__ == "__main__":
    main()
