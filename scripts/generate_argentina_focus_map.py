#!/usr/bin/env python3
"""Generate the stable Argentina VP200 focus map from the latest available data."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import xarray as xr
from matplotlib.colors import TwoSlopeNorm

from generate_south_america_context_map import (
    ROOT,
    argentina_geometry,
    field_from_source,
    latest_source_file,
    normalize_longitudes,
    standardize_lat_lon,
    symmetric_levels,
)


DEFAULT_OUTPUT = ROOT / "public" / "maps" / "vp200_argentina_latest.png"
DEFAULT_METADATA_OUTPUT = ROOT / "public" / "maps" / "vp200_argentina_latest.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Argentina VP200 focus map")
    parser.add_argument("--root", default=str(ROOT), help="Project root")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output PNG path")
    parser.add_argument("--metadata-output", default=str(DEFAULT_METADATA_OUTPUT), help="Output JSON metadata path")
    parser.add_argument("--source-file", default="", help="Optional GRIB/NetCDF source file")
    return parser.parse_args()


def write_metadata(metadata: dict, output: Path) -> None:
    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "image": "/public/maps/vp200_argentina_latest.png",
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


def plot(field: xr.DataArray, metadata: dict, output: Path) -> None:
    field = standardize_lat_lon(normalize_longitudes(field))
    data = field.sel(lon=slice(-76, -50), lat=slice(-20, -58)) / 1e6
    levels = symmetric_levels(data)
    norm = TwoSlopeNorm(vmin=levels[0], vcenter=0.0, vmax=levels[-1])

    fig = plt.figure(figsize=(10.5, 11.2))
    ax = fig.add_axes([0.07, 0.17, 0.86, 0.74], projection=ccrs.PlateCarree())
    ax.set_extent((-76, -50, -58, -20), crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#edf5f6", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f7f4ea", alpha=0.25, zorder=0.5)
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
        linewidths=0.48,
        alpha=0.70,
        transform=ccrs.PlateCarree(),
        zorder=3,
    )
    ax.clabel(cs, inline=True, fontsize=7, fmt="%.1f")

    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.8, edgecolor="#172526", alpha=0.85, zorder=4)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.5, edgecolor="#36494a", alpha=0.76, zorder=4)
    ax.add_geometries([argentina_geometry()], ccrs.PlateCarree(), facecolor="none", edgecolor="black", linewidth=2.6, zorder=7)

    gl = ax.gridlines(draw_labels=True, linewidth=0.35, linestyle="--", color="#6b7f82", alpha=0.55)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 9, "color": "#425557"}
    gl.ylabel_style = {"size": 9, "color": "#425557"}

    # El mapa es angosto: titulo y fuente en dos lineas (en una sola se superponian).
    ax.set_title(f"VP200 200 hPa - {metadata['title']} | Argentina", loc="left", fontsize=14, weight="bold", pad=22)
    ax.text(0.0, 1.008, f"Fuente: {metadata['source']}", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9.5, color="#44585a")
    fig.text(
        0.07,
        0.118,
        f"Init: {metadata.get('init') or 'no disponible'} | Validez: {metadata.get('valid') or 'no disponible'} | Metodo: {metadata.get('method')}",
        fontsize=9.5,
        color="#33484a",
    )
    fig.text(
        0.07,
        0.093,
        "Sin climatologia ERA5/CDS disponible: este producto se rotula como potencial de velocidad pronosticado, no anomalia.",
        fontsize=9,
        color="#7c2d12" if metadata["kind"] == "forecast" else "#33484a",
    )
    cax = fig.add_axes([0.18, 0.048, 0.64, 0.027])
    cbar = fig.colorbar(cf, cax=cax, orientation="horizontal")
    cbar.set_label("Potencial de velocidad en 200 hPa (10^6 m2 s-1)")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"Mapa Argentina generado: {output}")
    print(f"Fuente usada: {metadata['source_file']}")


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    output = Path(args.output).resolve()
    metadata_output = Path(args.metadata_output).resolve()
    source = Path(args.source_file).resolve() if args.source_file else latest_source_file(root)
    field, metadata = field_from_source(source)
    plot(field, metadata, output)
    write_metadata(metadata, metadata_output)


if __name__ == "__main__":
    main()
