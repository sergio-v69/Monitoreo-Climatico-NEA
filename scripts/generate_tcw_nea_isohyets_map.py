#!/usr/bin/env python3
"""Generate precipitable-water isohyet contours focused on NEA Argentina."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np

from generate_tcw_nea_argentina_map import DOMAIN, source_from_args
from generate_tcw_south_america_map import (
    ROOT,
    argentina_geometry,
    find_coord_name,
    find_tcw_variable,
    find_time_name,
    dataset_init_time,
    normalize_longitudes,
    open_source_dataset,
    reduce_extra_dimensions,
    select_time,
)


DEFAULT_OUTPUT = ROOT / "public" / "maps" / "tcw_nea_isohyets_latest.png"
DEFAULT_METADATA_OUTPUT = ROOT / "public" / "maps" / "tcw_nea_isohyets_latest.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate NEA precipitable-water isohyets")
    parser.add_argument("source", nargs="?", default="", help="ERA5 NetCDF or ECMWF Open Data GRIB containing TCW")
    parser.add_argument("--datetime", default="", help="Optional valid datetime to select")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output PNG path")
    parser.add_argument("--metadata-output", default=str(DEFAULT_METADATA_OUTPUT), help="Output JSON metadata path")
    parser.add_argument("--download-latest", action="store_true", help="Download fresh ECMWF Open Data TCW")
    parser.add_argument("--opendata-source", default="google", choices=("ecmwf", "aws", "azure", "google"))
    parser.add_argument("--init", default="", help="Forecast initialization for Open Data fallback")
    return parser.parse_args()


def prepare_data(data, lat_name: str, lon_name: str):
    data = reduce_extra_dimensions(data, lat_name, lon_name)
    data = normalize_longitudes(data, lon_name)
    if data[lat_name][0] > data[lat_name][-1]:
        data = data.sortby(lat_name)
    data = data.sel({lon_name: slice(DOMAIN[0], DOMAIN[1]), lat_name: slice(DOMAIN[2], DOMAIN[3])})
    if data.size == 0 or not np.isfinite(data.values).any():
        raise ValueError("El recorte NEA no contiene datos finitos.")
    return data


def plot_isohyets(data, lat_name: str, lon_name: str, valid_time: str | None, output: Path, source_file: Path, source_label: str, init_time: str | None) -> None:
    data = prepare_data(data, lat_name, lon_name)
    levels = np.arange(10, 71, 5)
    major_levels = np.arange(20, 71, 10)

    fig = plt.figure(figsize=(10.8, 9.2))
    ax = fig.add_axes([0.065, 0.155, 0.84, 0.73], projection=ccrs.PlateCarree())
    ax.set_extent(DOMAIN, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#e8f2f3", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f4efe4", zorder=0.5)

    shade = ax.contourf(
        data[lon_name],
        data[lat_name],
        data,
        levels=[0, 20, 30, 40, 50, 60, 80],
        colors=["#d9e8e5", "#b6d7c8", "#f1e58a", "#f4b45f", "#e56b4f", "#b83280"],
        alpha=0.72,
        extend="max",
        transform=ccrs.PlateCarree(),
        zorder=2,
    )
    thin = ax.contour(
        data[lon_name],
        data[lat_name],
        data,
        levels=levels,
        colors="#334155",
        linewidths=0.55,
        alpha=0.62,
        transform=ccrs.PlateCarree(),
        zorder=3,
    )
    major = ax.contour(
        data[lon_name],
        data[lat_name],
        data,
        levels=major_levels,
        colors="#111827",
        linewidths=1.15,
        transform=ccrs.PlateCarree(),
        zorder=4,
    )
    ax.clabel(major, inline=True, fontsize=8.5, fmt="%d mm")

    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.75, edgecolor="#334155", alpha=0.85, zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.65, edgecolor="#475569", alpha=0.85, zorder=5)
    ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.40, edgecolor="#64748b", alpha=0.62, zorder=5)
    ax.add_geometries([argentina_geometry()], ccrs.PlateCarree(), facecolor="none", edgecolor="#020617", linewidth=2.1, zorder=7)

    gl = ax.gridlines(draw_labels=True, linewidth=0.35, linestyle="--", color="#94a3b8", alpha=0.55)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 8.5, "color": "#334155"}
    gl.ylabel_style = {"size": 8.5, "color": "#334155"}

    cax = fig.add_axes([0.20, 0.080, 0.56, 0.027])
    cbar = fig.colorbar(shade, cax=cax, orientation="horizontal")
    cbar.set_label("Agua precipitable total (mm equivalentes; 1 kg/m2 aprox. 1 mm)", labelpad=7)
    cbar.ax.xaxis.set_label_position("top")

    prefix = "ERA5" if source_label == "ERA5/Copernicus" else "ECMWF"
    fig.text(0.065, 0.955, f"{prefix} | Isolineas de agua precipitable - NEA de Argentina", fontsize=15, weight="bold")
    init_label = f"Init: {init_time} UTC | " if init_time else ""
    fig.text(
        0.065,
        0.927,
        f"{init_label}Valido: {valid_time or 'no disponible'} UTC | Fuente: {source_label} | Lineas cada 5 mm; rotulos cada 10 mm",
        fontsize=9.5,
    )
    fig.text(
        0.065,
        0.022,
        f"Archivo: {source_file.name} | Isolineas de agua precipitable en columna (no son isohietas: no representan lluvia observada ni prevista).",
        fontsize=8.2,
        color="#334155",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_metadata(metadata_output: Path, source_file: Path, variable: str, valid_time: str | None, source_label: str, init_time: str | None) -> None:
    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "image": "/public/maps/tcw_nea_isohyets_latest.png",
        "product": "Isolineas de agua precipitable - NEA Argentina",
        "source": source_label,
        "variable": variable,
        "init": init_time,
        "valid": valid_time,
        "units": "mm equivalentes",
        "interval": "5 mm",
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

    print(f"Leyendo archivo de agua precipitable para isolineas NEA: {source_file}")
    ds, source_label = open_source_dataset(source_file)
    lat_name = find_coord_name(ds, ("latitude", "lat"))
    lon_name = find_coord_name(ds, ("longitude", "lon"))
    time_name = find_time_name(ds)
    var_name = find_tcw_variable(ds)
    init_time = dataset_init_time(ds)
    field, valid_time = select_time(ds[var_name], time_name, args.datetime)
    plot_isohyets(field, lat_name, lon_name, valid_time, output, source_file, source_label, init_time)
    write_metadata(metadata_output, source_file, var_name, valid_time, source_label, init_time)
    print(f"Mapa de isolineas TCW NEA generado: {output}")
    print(f"Metadata de isolineas TCW NEA generada: {metadata_output}")


if __name__ == "__main__":
    main()
