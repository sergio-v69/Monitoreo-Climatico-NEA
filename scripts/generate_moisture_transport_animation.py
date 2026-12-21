#!/usr/bin/env python3
"""Generate a 3-day IVT animation from ECMWF Open Data moisture fields."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
from ecmwf.opendata import Client as OpenDataClient
from matplotlib.animation import FuncAnimation, PillowWriter

from generate_moisture_transport_map import (
    DEFAULT_GRIB,
    LEVELS_HPA,
    ROOT,
    compute_ivt,
    open_grib,
)
from generate_south_america_context_map import argentina_geometry, draw_nino_box, parse_datetime


DEFAULT_OUTPUT = ROOT / "public" / "maps" / "moisture_transport_3days_latest.gif"
DEFAULT_METADATA_OUTPUT = ROOT / "public" / "maps" / "moisture_transport_3days_latest.json"
DOMAIN = (-180, -30, -60, 30)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate 3-day IVT animation")
    parser.add_argument("--root", default=str(ROOT), help="Project root")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output GIF path")
    parser.add_argument("--metadata-output", default=str(DEFAULT_METADATA_OUTPUT), help="Output JSON metadata path")
    parser.add_argument("--opendata-source", default="google", choices=["ecmwf", "aws", "azure", "google"])
    parser.add_argument("--init", default="", help="Latest initialization. Defaults to today's 00 UTC run.")
    parser.add_argument("--days", type=int, default=3, help="Number of daily 00 UTC runs to animate")
    parser.add_argument("--download-missing", action="store_true", help="Download missing daily GRIB files")
    return parser.parse_args()


def default_init() -> datetime:
    now = datetime.now(timezone.utc)
    return now.replace(hour=0, minute=0, second=0, microsecond=0)


def history_path(root: Path, init: datetime) -> Path:
    return root / "work" / "moisture_transport_history" / f"ecmwf_open_data_q_uv_{init:%Y%m%d%H}.grib2"


def download_forecast(path: Path, source: str, init: datetime) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    request = {
        "date": init.strftime("%Y%m%d"),
        "time": init.strftime("%H"),
        "levtype": "pl",
        "levelist": LEVELS_HPA,
        "param": ["q", "u", "v"],
        "step": list(range(24, 49, 3)),
        "stream": "oper",
        "type": "fc",
        "target": str(path),
    }
    print(f"Descargando humedad/viento para animacion: init {init:%Y-%m-%d %HZ}")
    OpenDataClient(source=source).retrieve(**request)


def available_sources(root: Path, latest_init: datetime, days: int, source: str, download_missing: bool) -> list[Path]:
    sources = []
    for offset in range(days - 1, -1, -1):
        init = latest_init - timedelta(days=offset)
        path = history_path(root, init)
        if not path.exists() and offset == 0 and DEFAULT_GRIB.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(DEFAULT_GRIB.read_bytes())
        if not path.exists() and download_missing:
            try:
                download_forecast(path, source, init)
            except Exception as exc:
                print(f"WARNING: no se pudo descargar init {init:%Y-%m-%d %HZ}: {exc}")
                if path.exists():
                    path.unlink()
        if path.exists():
            sources.append(path)
    if len(sources) < 2:
        raise FileNotFoundError("Se necesitan al menos dos GRIB diarios de humedad para animar.")
    return sources


def prepare_frames(sources: list[Path]) -> tuple[list[dict], np.ndarray]:
    frames = []
    all_values = []
    for source in sources:
        ds = open_grib(source)
        ivt, qu, qv, metadata = compute_ivt(ds)
        data = ivt.sel(lon=slice(DOMAIN[0], DOMAIN[1]), lat=slice(DOMAIN[3], DOMAIN[2]))
        uvec = qu.sel(lon=slice(DOMAIN[0], DOMAIN[1]), lat=slice(DOMAIN[3], DOMAIN[2]))
        vvec = qv.sel(lon=slice(DOMAIN[0], DOMAIN[1]), lat=slice(DOMAIN[3], DOMAIN[2]))
        frames.append({"source": source, "data": data, "u": uvec, "v": vvec, "metadata": metadata})
        values = np.asarray(data.values)
        all_values.append(values[np.isfinite(values)])
    finite = np.concatenate([values for values in all_values if values.size])
    vmax = max(250.0, float(np.nanpercentile(finite, 98))) if finite.size else 500.0
    return frames, np.linspace(0, vmax, 16)


def draw_static_layers(ax) -> None:
    ax.set_extent(DOMAIN, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#edf5f6", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f5f1e8", alpha=0.36, zorder=0.5)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.75, edgecolor="#172526", alpha=0.86, zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.45, edgecolor="#36494a", alpha=0.76, zorder=5)
    ax.add_geometries([argentina_geometry()], ccrs.PlateCarree(), facecolor="none", edgecolor="black", linewidth=2.3, zorder=8)
    draw_nino_box(ax, -170, -120, -5, 5, "Niño 3.4")
    draw_nino_box(ax, -160, -150, -5, 5, "Niño 4")
    draw_nino_box(ax, -150, -90, -5, 5, "Niño 3")
    draw_nino_box(ax, -90, -80, -10, 0, "Niño 1+2")
    gl = ax.gridlines(draw_labels=True, linewidth=0.35, linestyle="--", color="#6b7f82", alpha=0.55)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 9, "color": "#425557"}
    gl.ylabel_style = {"size": 9, "color": "#425557"}


def build_animation(frames: list[dict], levels: np.ndarray, output: Path) -> None:
    fig = plt.figure(figsize=(15.8, 8.8))
    ax = fig.add_axes([0.045, 0.18, 0.91, 0.71], projection=ccrs.PlateCarree())
    title = fig.text(0.046, 0.93, "", fontsize=17, weight="bold", color="#132021")
    source_text = fig.text(0.955, 0.932, "Fuente: ECMWF Open Data", ha="right", fontsize=10, color="#44585a")
    info_text = fig.text(0.046, 0.126, "", fontsize=10, color="#33484a")
    fig.text(0.046, 0.099, "Sombreado: magnitud IVT. Flechas: direccion del transporte integrado de vapor de agua.", fontsize=9.5, color="#33484a")
    cax = fig.add_axes([0.16, 0.057, 0.68, 0.032])

    def render(index: int):
        ax.clear()
        draw_static_layers(ax)
        frame = frames[index]
        data = frame["data"]
        uvec = frame["u"]
        vvec = frame["v"]
        cf = ax.contourf(data.lon, data.lat, data, levels=levels, cmap="YlGnBu", extend="max", transform=ccrs.PlateCarree(), zorder=2)
        cs = ax.contour(data.lon, data.lat, data, levels=levels[3::3], colors="#203238", linewidths=0.45, alpha=0.62, transform=ccrs.PlateCarree(), zorder=3)
        labels = ax.clabel(cs, inline=True, fontsize=7, fmt="%.0f")
        step_lat = max(1, int(len(data.lat) / 22))
        step_lon = max(1, int(len(data.lon) / 34))
        qv = ax.quiver(
            data.lon.values[::step_lon],
            data.lat.values[::step_lat],
            uvec.values[::step_lat, ::step_lon],
            vvec.values[::step_lat, ::step_lon],
            transform=ccrs.PlateCarree(),
            color="#102a43",
            alpha=0.72,
            width=0.0019,
            scale=18000,
            zorder=4,
        )
        meta = frame["metadata"]
        title.set_text("Animacion IVT - ultimos 3 dias")
        source_text.set_text(f"Fuente: {meta['source']}")
        info_text.set_text(
            f"Init: {meta.get('init') or 'no disponible'} | Validez: {meta.get('valid') or 'no disponible'} | Niveles: {meta['levels']} hPa"
        )
        if index == 0:
            cax.clear()
            cbar = fig.colorbar(cf, cax=cax, orientation="horizontal")
            cbar.set_label("IVT aproximado (kg m-1 s-1)")
        return [title, source_text, info_text]

    animation = FuncAnimation(fig, render, frames=len(frames), interval=1200, blit=False, repeat=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    animation.save(output, writer=PillowWriter(fps=0.8), dpi=150)
    plt.close(fig)
    print(f"Animacion de humedad generada: {output}")


def write_metadata(frames: list[dict], sources: list[Path], output: Path) -> None:
    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "image": "/public/maps/moisture_transport_3days_latest.gif",
        "product": "Animacion de transporte integrado de vapor de agua",
        "source": "ECMWF Open Data",
        "frameCount": len(frames),
        "inits": [frame["metadata"].get("init") for frame in frames],
        "validPeriods": [frame["metadata"].get("valid") for frame in frames],
        "levels": frames[-1]["metadata"].get("levels") if frames else None,
        "sourceFiles": [str(source) for source in sources],
        "units": "kg m-1 s-1",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    output = Path(args.output).resolve()
    metadata_output = Path(args.metadata_output).resolve()
    latest_init = parse_datetime(args.init) if args.init else default_init()
    sources = available_sources(root, latest_init, args.days, args.opendata_source, args.download_missing)
    frames, levels = prepare_frames(sources)
    build_animation(frames, levels, output)
    write_metadata(frames, sources, metadata_output)


if __name__ == "__main__":
    main()
