#!/usr/bin/env python3
"""Generate an ERA5 total column water map for South America and Niño 3.4."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from cartopy.io import shapereader
from ecmwf.opendata import Client as OpenDataClient
from matplotlib.colors import LinearSegmentedColormap
from shapely.ops import unary_union


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "public" / "maps" / "tcw_south_america_pacific_nino34_latest.png"
DEFAULT_METADATA_OUTPUT = ROOT / "public" / "maps" / "tcw_south_america_pacific_nino34_latest.json"
DEFAULT_FORECAST_GRIB = ROOT / "work" / "tcw_forecast_latest" / "ecmwf_open_data_tcw.grib2"
TCW_VARIABLES = ("tcw", "tcwv", "total_column_water", "total_column_water_vapour")
DOMAIN = (-180.0, -30.0, -60.0, 35.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate South America/Pacific ERA5 TCW map")
    parser.add_argument("netcdf", nargs="?", default="", help="Path to ERA5/Copernicus NetCDF file containing TCW/TCWV")
    parser.add_argument("--datetime", default="", help="Optional valid datetime to select, e.g. 2026-09-04T12:00")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output PNG path")
    parser.add_argument("--metadata-output", default=str(DEFAULT_METADATA_OUTPUT), help="Output JSON metadata path")
    parser.add_argument("--projection", default="platecarree", choices=("platecarree", "orthographic"))
    parser.add_argument("--vmin", type=float, default=0.0, help="Color scale minimum in kg/m2")
    parser.add_argument("--vmax", type=float, default=70.0, help="Color scale maximum in kg/m2")
    parser.add_argument("--inches", action="store_true", help="Use inches on the color bar instead of kg/m2")
    parser.add_argument("--download-latest", action="store_true", help="Download fresh ECMWF Open Data TCW if no ERA5 NetCDF is supplied")
    parser.add_argument("--opendata-source", default="google", choices=("ecmwf", "aws", "azure", "google"))
    parser.add_argument("--init", default="", help="Forecast initialization for Open Data fallback. Defaults to today's 00 UTC run.")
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


def download_latest_forecast(source: str, init_arg: str) -> Path:
    init = parse_datetime(init_arg) if init_arg else default_init()
    DEFAULT_FORECAST_GRIB.parent.mkdir(parents=True, exist_ok=True)
    temp_target = DEFAULT_FORECAST_GRIB.with_suffix(DEFAULT_FORECAST_GRIB.suffix + ".tmp")
    if temp_target.exists():
        temp_target.unlink()
    request = {
        "date": init.strftime("%Y%m%d"),
        "time": init.strftime("%H"),
        "stream": "oper",
        "type": "fc",
        "step": list(range(24, 49, 3)),
        "param": ["tcw"],
        "target": str(temp_target),
    }
    print(f"Descargando TCW ECMWF Open Data desde {source}: init {init:%Y-%m-%d %HZ}, pasos +24 a +48 h")
    OpenDataClient(source=source).retrieve(**request)
    temp_target.replace(DEFAULT_FORECAST_GRIB)
    return DEFAULT_FORECAST_GRIB


def find_coord_name(ds: xr.Dataset, candidates: tuple[str, ...]) -> str:
    for name in candidates:
        if name in ds.coords or name in ds.dims:
            return name
    raise ValueError(f"No se encontraron coordenadas compatibles: {', '.join(candidates)}")


def find_time_name(ds: xr.Dataset) -> str | None:
    for name in ("valid_time", "time", "date"):
        if name in ds.coords or name in ds.dims:
            return name
    return None


def find_tcw_variable(ds: xr.Dataset) -> str:
    lower_lookup = {name.lower(): name for name in ds.data_vars}
    for candidate in TCW_VARIABLES:
        if candidate in lower_lookup:
            return lower_lookup[candidate]
    for name, da in ds.data_vars.items():
        long_name = str(da.attrs.get("long_name", "")).lower()
        standard_name = str(da.attrs.get("standard_name", "")).lower()
        if "total column water" in long_name or "total_column_water" in standard_name:
            return name
    raise ValueError(
        "No se encontro una variable de agua precipitable total. "
        f"Nombres aceptados: {', '.join(TCW_VARIABLES)}"
    )


def normalize_longitudes(data: xr.DataArray, lon_name: str) -> xr.DataArray:
    lon = data[lon_name]
    if float(lon.max()) > 180.0:
        data = data.assign_coords({lon_name: (((lon + 180.0) % 360.0) - 180.0)})
    return data.sortby(lon_name)


def select_time(data: xr.DataArray, time_name: str | None, requested: str) -> tuple[xr.DataArray, str | None]:
    if time_name is None or time_name not in data.coords and time_name not in data.dims:
        return data.squeeze(), None
    if requested and time_name in data.dims:
        selected = data.sel({time_name: np.datetime64(requested)}, method="nearest")
    elif requested and "step" in data.dims and time_name in data.coords:
        deltas = np.abs(data[time_name].values - np.datetime64(requested))
        selected = data.isel(step=int(np.argmin(deltas)))
    elif time_name in data.dims:
        selected = data.isel({time_name: 0})
    elif "step" in data.dims:
        selected = data.isel(step=0)
    else:
        selected = data.squeeze()
    value = selected[time_name].values
    if np.ndim(value) > 0:
        value = value.item()
    valid_time = str(value)[:16]
    return selected.squeeze(), valid_time


def dataset_init_time(ds: xr.Dataset) -> str | None:
    if "time" not in ds.coords:
        return None
    value = ds["time"].values
    if np.ndim(value) > 0:
        value = value.flat[0]
    return str(value)[:16]


def reduce_extra_dimensions(data: xr.DataArray, lat_name: str, lon_name: str) -> xr.DataArray:
    extra_dims = [dim for dim in data.dims if dim not in (lat_name, lon_name)]
    for dim in extra_dims:
        print(f"Dimension extra detectada ({dim}); se usa el primer indice disponible.")
        data = data.isel({dim: 0})
    return data.transpose(lat_name, lon_name)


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


def draw_nino_box(ax, lon_min: float, lon_max: float, lat_min: float, lat_max: float, label: str) -> None:
    xs = [lon_min, lon_max, lon_max, lon_min, lon_min]
    ys = [lat_min, lat_min, lat_max, lat_max, lat_min]
    ax.plot(xs, ys, color="#fff200", linewidth=2.0, linestyle="--", transform=ccrs.PlateCarree(), zorder=8)
    ax.text(
        (lon_min + lon_max) / 2,
        lat_max + 1.2,
        label,
        color="#fff200",
        fontsize=8.5,
        weight="bold",
        ha="center",
        transform=ccrs.PlateCarree(),
        zorder=8,
        path_effects=[],
    )


def tcw_colormap() -> LinearSegmentedColormap:
    colors = [
        "#101418",
        "#26333a",
        "#14515d",
        "#0a7f75",
        "#55a630",
        "#d9e021",
        "#ffb000",
        "#f85e00",
        "#d0003b",
        "#7b1fa2",
        "#f725d7",
    ]
    return LinearSegmentedColormap.from_list("tcw_weather", colors, N=256)


def projection_for(name: str):
    if name == "orthographic":
        return ccrs.Orthographic(central_longitude=-95, central_latitude=-12)
    return ccrs.PlateCarree()


def plot_map(
    data: xr.DataArray,
    lat_name: str,
    lon_name: str,
    valid_time: str | None,
    output: Path,
    projection: str,
    vmin: float,
    vmax: float,
    inches: bool,
    source_file: Path,
    source_label: str,
    init_time: str | None,
) -> None:
    data = reduce_extra_dimensions(data, lat_name, lon_name)
    data = normalize_longitudes(data, lon_name)
    if data[lat_name][0] > data[lat_name][-1]:
        data = data.sortby(lat_name)
    data = data.sel({lon_name: slice(DOMAIN[0], DOMAIN[1]), lat_name: slice(DOMAIN[2], DOMAIN[3])})
    if data.size == 0 or not np.isfinite(data.values).any():
        raise ValueError("El recorte regional no contiene datos finitos.")

    plot_data = data / 25.4 if inches else data
    scale_min = vmin / 25.4 if inches else vmin
    scale_max = vmax / 25.4 if inches else vmax
    levels = np.linspace(scale_min, scale_max, 29)
    unit = "inch" if inches else "kg/m2"
    colorbar_label = "Agua precipitable total (inch)" if inches else "Agua precipitable total (kg/m2; 1 kg/m2 aprox. 1 mm)"

    fig = plt.figure(figsize=(15.8, 9.0))
    ax = fig.add_axes([0.045, 0.09, 0.82, 0.81], projection=projection_for(projection))
    ax.set_extent(DOMAIN, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#08111a", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#2d241c", alpha=0.38, zorder=0.5)

    cf = ax.contourf(
        plot_data[lon_name],
        plot_data[lat_name],
        plot_data,
        levels=levels,
        cmap=tcw_colormap(),
        extend="max",
        transform=ccrs.PlateCarree(),
        zorder=2,
    )
    contour_levels = np.arange(max(10, int(vmin + 10)), int(vmax) + 1, 10)
    if inches:
        contour_levels = contour_levels / 25.4
    cs = ax.contour(
        plot_data[lon_name],
        plot_data[lat_name],
        plot_data,
        levels=contour_levels,
        colors="#f8fafc",
        linewidths=0.35,
        alpha=0.50,
        transform=ccrs.PlateCarree(),
        zorder=3,
    )
    ax.clabel(cs, inline=True, fontsize=7, fmt="%.1f" if inches else "%.0f")

    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.8, edgecolor="#f8fafc", alpha=0.86, zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.48, edgecolor="#e5e7eb", alpha=0.72, zorder=5)
    ax.add_geometries([argentina_geometry()], ccrs.PlateCarree(), facecolor="none", edgecolor="#ffffff", linewidth=2.4, zorder=7)

    draw_nino_box(ax, -170, -120, -5, 5, "Niño 3.4")
    draw_nino_box(ax, -160, -150, -5, 5, "Niño 4")
    draw_nino_box(ax, -150, -90, -5, 5, "Niño 3")
    draw_nino_box(ax, -90, -80, -10, 0, "Niño 1+2")

    gl = ax.gridlines(draw_labels=True, linewidth=0.35, linestyle="--", color="#e5e7eb", alpha=0.40)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 9, "color": "#172526"}
    gl.ylabel_style = {"size": 9, "color": "#172526"}

    cax = fig.add_axes([0.895, 0.15, 0.024, 0.69])
    cbar = fig.colorbar(cf, cax=cax, orientation="vertical")
    cbar.set_label(colorbar_label, fontsize=10)

    prefix = "ERA5" if source_label == "ERA5/Copernicus" else "ECMWF"
    fig.text(0.045, 0.955, f"{prefix} | Agua precipitable total - Sudamerica y Pacifico Niño 3.4", fontsize=16, weight="bold")
    init_label = f"Init: {init_time} UTC | " if init_time else ""
    fig.text(0.045, 0.928, f"{init_label}Valido: {valid_time or 'no disponible'} UTC | Fuente: {source_label} | Unidad: {unit}", fontsize=10.5)
    fig.text(0.045, 0.028, f"Archivo: {source_file.name} | Dominio: 180W-30W, 60S-35N | 1 kg/m2 equivale aproximadamente a 1 mm", fontsize=8.5, color="#334155")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def add_valid_time(ds: xr.Dataset) -> xr.Dataset:
    if "valid_time" in ds.coords or "step" not in ds.coords:
        return ds
    return ds.assign_coords(valid_time=("step", (ds.time + ds.step).values))


def open_source_dataset(source_file: Path) -> tuple[xr.Dataset, str]:
    suffixes = "".join(source_file.suffixes).lower()
    if ".grib" in suffixes:
        ds = xr.open_dataset(str(source_file), engine="cfgrib", backend_kwargs={"indexpath": ""})
        return add_valid_time(ds), "ECMWF Open Data"
    return xr.open_dataset(source_file), "ERA5/Copernicus"


def write_metadata(
    output: Path,
    metadata_output: Path,
    source_file: Path,
    variable: str,
    valid_time: str | None,
    source_label: str,
    init_time: str | None,
) -> None:
    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "image": "/public/maps/tcw_south_america_pacific_nino34_latest.png",
        "product": "Agua precipitable total" if source_label == "ERA5/Copernicus" else "Agua precipitable total pronosticada",
        "source": source_label,
        "variable": variable,
        "init": init_time,
        "valid": valid_time,
        "units": "kg/m2",
        "sourceFile": str(source_file),
    }
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.netcdf:
        source_file = Path(args.netcdf).resolve()
    elif args.download_latest:
        try:
            source_file = download_latest_forecast(args.opendata_source, args.init)
        except Exception as exc:
            if not DEFAULT_FORECAST_GRIB.exists():
                raise
            print(f"WARNING: no se pudo descargar un TCW nuevo ({exc}). Uso el ultimo GRIB TCW valido.")
            source_file = DEFAULT_FORECAST_GRIB
    else:
        raise ValueError("Indica un NetCDF ERA5/TCW o usa --download-latest para el respaldo ECMWF Open Data.")
    output = Path(args.output).resolve()
    metadata_output = Path(args.metadata_output).resolve()
    if not source_file.exists():
        raise FileNotFoundError(f"No existe el NetCDF indicado: {source_file}")

    print(f"Leyendo archivo de agua precipitable: {source_file}")
    ds, source_label = open_source_dataset(source_file)
    lat_name = find_coord_name(ds, ("latitude", "lat"))
    lon_name = find_coord_name(ds, ("longitude", "lon"))
    time_name = find_time_name(ds)
    var_name = find_tcw_variable(ds)
    print(f"Variable detectada: {var_name}; coordenadas: {lat_name}/{lon_name}")

    init_time = dataset_init_time(ds)
    field, valid_time = select_time(ds[var_name], time_name, args.datetime)
    plot_map(field, lat_name, lon_name, valid_time, output, args.projection, args.vmin, args.vmax, args.inches, source_file, source_label, init_time)
    write_metadata(output, metadata_output, source_file, var_name, valid_time, source_label, init_time)
    print(f"Mapa TCW generado: {output}")
    print(f"Metadata TCW generada: {metadata_output}")


if __name__ == "__main__":
    main()
