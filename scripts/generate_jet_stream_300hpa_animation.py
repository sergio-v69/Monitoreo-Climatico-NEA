#!/usr/bin/env python3
"""Generate a 3-hourly 300 hPa jet stream animation from NOAA GFS 0.25 NOMADS."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from generate_jet_stream_300hpa import (
    DOMAIN,
    MS_TO_KMH,
    MS_TO_KT,
    ROOT,
    cached_file,
    coord_name,
    download_latest,
    download_url,
    draw_labels,
    gfs_url,
    jet_colormap,
    open_wind_dataset,
    prepare_component,
    valid_time,
    variable_by_short_name,
)


DEFAULT_OUTPUT = ROOT / "public" / "maps" / "jet_stream_300hpa_3days_latest.gif"
DEFAULT_METADATA_OUTPUT = ROOT / "public" / "data" / "jet_stream_300hpa_3days_latest.json"
DEFAULT_WORKDIR = ROOT / "work" / "jet_stream"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a 3-hourly 300 hPa jet stream animation from NOAA GFS")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output GIF path")
    parser.add_argument("--metadata-output", default=str(DEFAULT_METADATA_OUTPUT), help="Output JSON metadata path")
    parser.add_argument("--workdir", default=str(DEFAULT_WORKDIR), help="Download/cache directory")
    parser.add_argument("--start-forecast-hour", type=int, default=0, help="First forecast hour")
    parser.add_argument("--end-forecast-hour", type=int, default=72, help="Last forecast hour")
    parser.add_argument("--step-hours", type=int, default=3, help="Frame interval in hours")
    parser.add_argument("--level", type=int, default=300, help="Pressure level in hPa")
    parser.add_argument("--units", choices=("kt", "kmh"), default="kt", help="Wind speed units")
    parser.add_argument("--init", default="latest", help="GFS cycle as latest or YYYYMMDDHH/YYYY-MM-DDTHH")
    parser.add_argument("--max-cycle-lookback", type=int, default=12, help="Number of 6-hour cycles to try")
    parser.add_argument("--fps", type=float, default=1.7, help="GIF frames per second")
    return parser.parse_args()


def forecast_hours(start: int, end: int, step: int) -> list[int]:
    if step <= 0:
        raise ValueError("--step-hours debe ser mayor que cero.")
    if end < start:
        raise ValueError("--end-forecast-hour debe ser mayor o igual que --start-forecast-hour.")
    return list(range(start, end + 1, step))


def ensure_frame(workdir: Path, init: datetime, forecast_hour: int, level: int) -> tuple[Path, str]:
    target = cached_file(workdir, init, forecast_hour, level)
    url = gfs_url(init, forecast_hour, level)
    if target.exists() and target.stat().st_size > 1024 * 32:
        print(f"Usando cache GFS: {target.name}")
        return target, url
    print(f"Descargando GFS NOMADS init {init:%Y-%m-%d %HZ}, f{forecast_hour:03d}, {level} hPa")
    download_url(url, target)
    return target, url


def load_frame(path: Path, init: datetime, forecast_hour: int, level: int, units: str) -> dict:
    ds = open_wind_dataset(path, level)
    lat_name = coord_name(ds, ("latitude", "lat"))
    lon_name = coord_name(ds, ("longitude", "lon"))
    u_name = variable_by_short_name(ds, "u", ("u", "ugrd", "UGRD"))
    v_name = variable_by_short_name(ds, "v", ("v", "vgrd", "VGRD"))
    u = prepare_component(ds[u_name], lat_name, lon_name)
    v = prepare_component(ds[v_name], lat_name, lon_name)
    speed_ms = np.sqrt(u**2 + v**2)
    speed = speed_ms * (MS_TO_KT if units == "kt" else MS_TO_KMH)
    return {
        "path": path,
        "forecastHour": forecast_hour,
        "valid": valid_time(ds, init, forecast_hour),
        "u": u,
        "v": v,
        "speed": speed,
    }


def collect_frames(args: argparse.Namespace) -> tuple[datetime, list[dict], list[str]]:
    workdir = Path(args.workdir).resolve()
    hours = forecast_hours(args.start_forecast_hour, args.end_forecast_hour, args.step_hours)
    probe_hour = hours[0] if hours[0] > 0 else min(6, hours[-1])
    _, init, _ = download_latest(workdir, probe_hour, args.level, args.init, args.max_cycle_lookback)
    frames = []
    urls = []
    for hour in hours:
        try:
            path, url = ensure_frame(workdir, init, hour, args.level)
        except (HTTPError, URLError, TimeoutError, RuntimeError) as exc:
            print(f"WARNING: se omite f{hour:03d}; NOMADS no devolvio datos validos: {exc}")
            continue
        frames.append(load_frame(path, init, hour, args.level, args.units))
        urls.append(url)
    if len(frames) < 2:
        raise RuntimeError("Se necesitan al menos dos cuadros GFS validos para generar la animacion.")
    return init, frames, urls


def draw_static_layers(ax) -> None:
    ax.set_facecolor("#07111f")
    ax.set_extent(DOMAIN, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#07111f", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#111827", alpha=0.86, zorder=0.4)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.72, edgecolor="#e5e7eb", alpha=0.9, zorder=6)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.50, edgecolor="#cbd5e1", alpha=0.78, zorder=6)
    gl = ax.gridlines(draw_labels=True, linewidth=0.33, linestyle="--", color="#94a3b8", alpha=0.42)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 8, "color": "#cbd5e1"}
    gl.ylabel_style = {"size": 8, "color": "#cbd5e1"}
    draw_labels(ax)


def levels_for_units(units: str) -> tuple[np.ndarray, np.ndarray, str]:
    if units == "kt":
        return np.arange(40, 181, 10), np.arange(60, 181, 20), "Velocidad del viento a 300 hPa (kt)"
    return np.arange(75, 331, 15), np.arange(110, 331, 35), "Velocidad del viento a 300 hPa (km/h)"


def build_animation(init: datetime, frames: list[dict], output: Path, units: str, fps: float) -> None:
    fill_levels, contour_levels, colorbar_label = levels_for_units(units)
    first = frames[0]["speed"]
    lon_name = coord_name(first.to_dataset(name="speed"), ("longitude", "lon"))
    lat_name = coord_name(first.to_dataset(name="speed"), ("latitude", "lat"))
    lons = first[lon_name].values
    lats = first[lat_name].values
    step_y = max(1, math.ceil(len(lats) / 74))
    step_x = max(1, math.ceil(len(lons) / 112))
    lon_grid, lat_grid = np.meshgrid(lons[::step_x], lats[::step_y])

    fig = plt.figure(figsize=(13.4, 8.1), facecolor="#07111f")
    ax = fig.add_axes([0.045, 0.170, 0.91, 0.710], projection=ccrs.PlateCarree())
    title = fig.text(0.045, 0.945, "Upper-level jet stream animation - 300 hPa", color="#f8fafc", fontsize=18, weight="bold")
    subtitle = fig.text(0.045, 0.914, "", color="#cbd5e1", fontsize=10.2)
    footer = fig.text(
        0.045,
        0.024,
        "Sombreado: velocidad del viento. Contornos: isotacas. Lineas con flecha: direccion del flujo a 300 hPa.",
        color="#cbd5e1",
        fontsize=8.8,
    )
    cax = fig.add_axes([0.19, 0.067, 0.62, 0.032])
    colorbar_drawn = {"done": False}

    def render(index: int):
        frame = frames[index]
        speed = frame["speed"]
        u = frame["u"]
        v = frame["v"]
        ax.clear()
        draw_static_layers(ax)
        cf = ax.contourf(
            lons,
            lats,
            speed.values,
            levels=fill_levels,
            cmap=jet_colormap(),
            extend="both",
            transform=ccrs.PlateCarree(),
            zorder=2,
        )
        cs = ax.contour(
            lons,
            lats,
            speed.values,
            levels=contour_levels,
            colors="#f8fafc",
            linewidths=0.56,
            alpha=0.76,
            transform=ccrs.PlateCarree(),
            zorder=3,
        )
        ax.clabel(cs, inline=True, fontsize=6.8, fmt="%d")
        ax.streamplot(
            lon_grid,
            lat_grid,
            u.values[::step_y, ::step_x],
            v.values[::step_y, ::step_x],
            color="#e0f2fe",
            linewidth=0.50,
            density=1.85,
            arrowsize=0.75,
            minlength=0.18,
            transform=ccrs.PlateCarree(),
            zorder=4,
        )
        valid = frame["valid"]
        subtitle.set_text(
            f"GFS init {init:%Y-%m-%d %HZ} | Valid {valid:%Y-%m-%d %HZ} | f{frame['forecastHour']:03d} | NOAA GFS 0.25 via NOMADS"
        )
        if not colorbar_drawn["done"]:
            cbar = fig.colorbar(cf, cax=cax, orientation="horizontal")
            cbar.set_label(colorbar_label, fontsize=10, color="#e5e7eb", labelpad=8)
            cbar.ax.xaxis.set_label_position("top")
            cbar.ax.tick_params(labelcolor="#e5e7eb", colors="#e5e7eb")
            cbar.outline.set_edgecolor("#94a3b8")
            colorbar_drawn["done"] = True
        return [title, subtitle, footer]

    animation = FuncAnimation(fig, render, frames=len(frames), interval=max(100, int(1000 / fps)), blit=False, repeat=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    animation.save(output, writer=PillowWriter(fps=fps), dpi=150)
    plt.close(fig)
    print(f"Animacion jet stream generada: {output}")


def write_metadata(metadata_output: Path, init: datetime, frames: list[dict], urls: list[str], units: str, output: Path) -> None:
    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "image": "/public/maps/jet_stream_300hpa_3days_latest.gif",
        "product": "Upper-level jet stream animation - 300 hPa",
        "source": "NOAA GFS 0.25 via NOMADS",
        "init": init.isoformat(),
        "firstValid": frames[0]["valid"].isoformat(),
        "lastValid": frames[-1]["valid"].isoformat(),
        "frameCount": len(frames),
        "forecastHours": [frame["forecastHour"] for frame in frames],
        "validTimes": [frame["valid"].isoformat() for frame in frames],
        "level": 300,
        "units": units,
        "domain": {"lonMin": DOMAIN[0], "lonMax": DOMAIN[1], "latMin": DOMAIN[2], "latMax": DOMAIN[3]},
        "sourceFiles": [str(frame["path"]) for frame in frames],
        "sourceUrls": urls,
        "output": str(output),
    }
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output = Path(args.output).resolve()
    metadata_output = Path(args.metadata_output).resolve()
    init, frames, urls = collect_frames(args)
    build_animation(init, frames, output, args.units, args.fps)
    write_metadata(metadata_output, init, frames, urls, args.units, output)
    print(f"Metadata animacion jet stream generada: {metadata_output}")


if __name__ == "__main__":
    main()
