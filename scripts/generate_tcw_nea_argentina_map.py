#!/usr/bin/env python3
"""Generate a Total Column Water map focused on Northeast Argentina."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np

from generate_tcw_south_america_map import (
    DEFAULT_FORECAST_GRIB,
    ROOT,
    add_valid_time,
    argentina_geometry,
    default_init,
    download_latest_forecast,
    find_coord_name,
    find_tcw_variable,
    find_time_name,
    dataset_init_time,
    normalize_longitudes,
    open_source_dataset,
    parse_datetime,
    reduce_extra_dimensions,
    select_time,
    tcw_colormap,
)


DEFAULT_OUTPUT = ROOT / "public" / "maps" / "tcw_nea_argentina_latest.png"
DEFAULT_METADATA_OUTPUT = ROOT / "public" / "maps" / "tcw_nea_argentina_latest.json"
DOMAIN = (-67.5, -48.0, -36.5, -18.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate NEA Argentina TCW map")
    parser.add_argument("source", nargs="?", default="", help="ERA5 NetCDF or ECMWF Open Data GRIB containing TCW")
    parser.add_argument("--datetime", default="", help="Optional valid datetime to select")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output PNG path")
    parser.add_argument("--metadata-output", default=str(DEFAULT_METADATA_OUTPUT), help="Output JSON metadata path")
    parser.add_argument("--vmin", type=float, default=0.0, help="Color scale minimum in kg/m2")
    parser.add_argument("--vmax", type=float, default=70.0, help="Color scale maximum in kg/m2")
    parser.add_argument("--download-latest", action="store_true", help="Download fresh ECMWF Open Data TCW")
    parser.add_argument("--opendata-source", default="google", choices=("ecmwf", "aws", "azure", "google"))
    parser.add_argument("--init", default="", help="Forecast initialization for Open Data fallback")
    return parser.parse_args()


def source_from_args(args: argparse.Namespace) -> Path:
    if args.source:
        return Path(args.source).resolve()
    if args.download_latest:
        return download_latest_forecast(args.opendata_source, args.init)
    if DEFAULT_FORECAST_GRIB.exists():
        return DEFAULT_FORECAST_GRIB
    return download_latest_forecast(args.opendata_source, args.init)


def plot_map(
    data,
    lat_name: str,
    lon_name: str,
    valid_time: str | None,
    output: Path,
    vmin: float,
    vmax: float,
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
        raise ValueError("El recorte NEA no contiene datos finitos.")

    levels = np.linspace(vmin, vmax, 29)
    fig = plt.figure(figsize=(10.8, 9.2))
    ax = fig.add_axes([0.065, 0.09, 0.80, 0.80], projection=ccrs.PlateCarree())
    ax.set_extent(DOMAIN, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#08111a", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#2d241c", alpha=0.36, zorder=0.5)

    cf = ax.contourf(
        data[lon_name],
        data[lat_name],
        data,
        levels=levels,
        cmap=tcw_colormap(),
        extend="max",
        transform=ccrs.PlateCarree(),
        zorder=2,
    )
    cs = ax.contour(
        data[lon_name],
        data[lat_name],
        data,
        levels=np.arange(max(10, int(vmin + 10)), int(vmax) + 1, 10),
        colors="#f8fafc",
        linewidths=0.45,
        alpha=0.58,
        transform=ccrs.PlateCarree(),
        zorder=3,
    )
    ax.clabel(cs, inline=True, fontsize=7, fmt="%.0f")

    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.7, edgecolor="#f8fafc", alpha=0.82, zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.55, edgecolor="#e5e7eb", alpha=0.78, zorder=5)
    ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.35, edgecolor="#e5e7eb", alpha=0.45, zorder=5)
    ax.add_geometries([argentina_geometry()], ccrs.PlateCarree(), facecolor="none", edgecolor="#ffffff", linewidth=2.2, zorder=7)

    gl = ax.gridlines(draw_labels=True, linewidth=0.35, linestyle="--", color="#e5e7eb", alpha=0.38)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 8.5, "color": "#172526"}
    gl.ylabel_style = {"size": 8.5, "color": "#172526"}

    cax = fig.add_axes([0.89, 0.18, 0.028, 0.60])
    cbar = fig.colorbar(cf, cax=cax, orientation="vertical")
    cbar.set_label("Agua precipitable total (kg/m2; 1 kg/m2 aprox. 1 mm)", fontsize=9.5)

    prefix = "ERA5" if source_label == "ERA5/Copernicus" else "ECMWF"
    fig.text(0.065, 0.955, f"{prefix} | Agua precipitable total - NEA de Argentina", fontsize=15, weight="bold")
    init_label = f"Init: {init_time} UTC | " if init_time else ""
    fig.text(
        0.065,
        0.927,
        f"{init_label}Valido: {valid_time or 'no disponible'} UTC | Fuente: {source_label} | Dominio: NEA, Paraguay, Uruguay y sur de Brasil",
        fontsize=9.5,
    )
    fig.text(
        0.065,
        0.035,
        f"Archivo: {source_file.name} | Valores altos indican mayor contenido de vapor disponible, no precipitacion directa.",
        fontsize=8.2,
        color="#334155",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_metadata(metadata_output: Path, source_file: Path, variable: str, valid_time: str | None, source_label: str, init_time: str | None) -> None:
    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "image": "/public/maps/tcw_nea_argentina_latest.png",
        "product": "Agua precipitable total - NEA Argentina",
        "source": source_label,
        "variable": variable,
        "init": init_time,
        "valid": valid_time,
        "units": "kg/m2",
        "domain": {"lonMin": DOMAIN[0], "lonMax": DOMAIN[1], "latMin": DOMAIN[2], "latMax": DOMAIN[3]},
        "sourceFile": str(source_file),
    }
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    args = parse_args()
    source_file = source_from_args(args)
    if not source_file.exists():
        raise FileNotFoundError(f"No existe el archivo indicado: {source_file}")
    output = Path(args.output).resolve()
    metadata_output = Path(args.metadata_output).resolve()

    print(f"Leyendo archivo de agua precipitable para NEA: {source_file}")
    ds, source_label = open_source_dataset(source_file)
    lat_name = find_coord_name(ds, ("latitude", "lat"))
    lon_name = find_coord_name(ds, ("longitude", "lon"))
    time_name = find_time_name(ds)
    var_name = find_tcw_variable(ds)
    init_time = dataset_init_time(ds)
    field, valid_time = select_time(ds[var_name], time_name, args.datetime)
    plot_map(field, lat_name, lon_name, valid_time, output, args.vmin, args.vmax, source_file, source_label, init_time)
    write_metadata(metadata_output, source_file, var_name, valid_time, source_label, init_time)
    print(f"Mapa TCW NEA generado: {output}")
    print(f"Metadata TCW NEA generada: {metadata_output}")


if __name__ == "__main__":
    main()
