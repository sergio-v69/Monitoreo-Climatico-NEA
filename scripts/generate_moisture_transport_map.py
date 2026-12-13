#!/usr/bin/env python3
"""Generate a stable moisture transport map for Argentina context.

The product uses ECMWF Open Data pressure-level q/u/v fields and computes an
approximate vertically integrated vapor transport (IVT). If a fresh download is
not available, the script falls back to the latest valid moisture GRIB under
work/.
"""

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
from ecmwf.opendata import Client as OpenDataClient

from generate_south_america_context_map import (
    ROOT,
    argentina_geometry,
    draw_nino_box,
    normalize_longitudes,
    parse_datetime,
    standardize_lat_lon,
)


GRAVITY = 9.80665
DEFAULT_OUTPUT = ROOT / "public" / "maps" / "moisture_transport_latest.png"
DEFAULT_METADATA_OUTPUT = ROOT / "public" / "maps" / "moisture_transport_latest.json"
DEFAULT_GRIB = ROOT / "work" / "moisture_transport_latest" / "ecmwf_open_data_q_uv_pressure_levels.grib2"
LEVELS_HPA = [1000, 925, 850, 700, 500]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate IVT moisture transport context map")
    parser.add_argument("--root", default=str(ROOT), help="Project root")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output PNG path")
    parser.add_argument("--metadata-output", default=str(DEFAULT_METADATA_OUTPUT), help="Output JSON metadata path")
    parser.add_argument("--source-file", default="", help="Optional q/u/v pressure-level GRIB source file")
    parser.add_argument("--download-latest", action="store_true", help="Try to download a fresh ECMWF Open Data GRIB")
    parser.add_argument("--opendata-source", default="google", choices=["ecmwf", "aws", "azure", "google"])
    parser.add_argument("--init", default="", help="Forecast initialization. Defaults to today's 00 UTC run.")
    return parser.parse_args()


def default_init() -> datetime:
    now = datetime.now(timezone.utc)
    return now.replace(hour=0, minute=0, second=0, microsecond=0)


def download_latest_forecast(root: Path, source: str, init_arg: str) -> Path:
    init = parse_datetime(init_arg) if init_arg else default_init()
    target = root / "work" / "moisture_transport_latest" / "ecmwf_open_data_q_uv_pressure_levels.grib2"
    temp_target = target.with_suffix(target.suffix + ".tmp")
    target.parent.mkdir(parents=True, exist_ok=True)
    if temp_target.exists():
        temp_target.unlink()
    request = {
        "date": init.strftime("%Y%m%d"),
        "time": init.strftime("%H"),
        "levtype": "pl",
        "levelist": LEVELS_HPA,
        "param": ["q", "u", "v"],
        "step": list(range(24, 49, 3)),
        "stream": "oper",
        "type": "fc",
        "target": str(temp_target),
    }
    print(f"Descargando humedad/viento ECMWF Open Data desde {source}: init {init:%Y-%m-%d %HZ}, pasos +24 a +48 h")
    OpenDataClient(source=source).retrieve(**request)
    temp_target.replace(target)
    return target


def latest_source_file(root: Path) -> Path:
    files = sorted(
        [
            *root.glob("work/moisture_transport_latest/*.grib"),
            *root.glob("work/moisture_transport_latest/*.grib2"),
            *root.glob("work/moisture_transport_history/*.grib"),
            *root.glob("work/moisture_transport_history/*.grib2"),
        ],
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    if files:
        return files[0]
    raise FileNotFoundError("No se encontro ningun GRIB de humedad valido en work/moisture_transport_latest/.")


def add_valid_time(ds: xr.Dataset) -> xr.Dataset:
    if "valid_time" in ds.coords or "step" not in ds.coords:
        return ds
    return ds.assign_coords(valid_time=("step", (ds.time + ds.step).values))


def open_grib(path: Path) -> xr.Dataset:
    ds = xr.open_dataset(
        str(path),
        engine="cfgrib",
        backend_kwargs={"indexpath": "", "filter_by_keys": {"typeOfLevel": "isobaricInhPa"}},
    )
    ds = standardize_lat_lon(normalize_longitudes(ds))
    return add_valid_time(ds)


def compute_ivt(ds: xr.Dataset) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, dict]:
    for var_name in ("q", "u", "v"):
        if var_name not in ds:
            raise ValueError(f"El GRIB no contiene {var_name} en niveles de presion.")

    q = ds["q"].mean("step", skipna=True) if "step" in ds["q"].dims else ds["q"]
    u = ds["u"].mean("step", skipna=True) if "step" in ds["u"].dims else ds["u"]
    v = ds["v"].mean("step", skipna=True) if "step" in ds["v"].dims else ds["v"]

    level_name = "isobaricInhPa" if "isobaricInhPa" in q.dims else "level"
    q = q.sortby(level_name)
    u = u.sortby(level_name)
    v = v.sortby(level_name)
    qu = (q * u).integrate(level_name) * 100.0 / GRAVITY
    qv = (q * v).integrate(level_name) * 100.0 / GRAVITY
    ivt = np.hypot(qu, qv).rename("ivt")
    qu = qu.rename("ivt_u")
    qv = qv.rename("ivt_v")

    init = str(ds.time.values)[:16] if "time" in ds.coords else ""
    if "valid_time" in ds.coords:
        valid_values = ds.valid_time.values
        valid = f"{str(valid_values[0])[:16]} a {str(valid_values[-1])[:16]}"
    else:
        valid = ""
    metadata = {
        "title": "Transporte integrado de vapor de agua pronosticado",
        "source": "ECMWF Open Data",
        "init": init,
        "valid": valid,
        "levels": ", ".join(str(level) for level in LEVELS_HPA),
        "kind": "forecast",
    }
    return ivt, qu, qv, metadata


def plot(ivt: xr.DataArray, qu: xr.DataArray, qv: xr.DataArray, metadata: dict, output: Path) -> None:
    ivt = standardize_lat_lon(normalize_longitudes(ivt))
    qu = standardize_lat_lon(normalize_longitudes(qu))
    qv = standardize_lat_lon(normalize_longitudes(qv))
    domain = (-180, -30, -60, 30)
    data = ivt.sel(lon=slice(domain[0], domain[1]), lat=slice(domain[3], domain[2]))
    uvec = qu.sel(lon=slice(domain[0], domain[1]), lat=slice(domain[3], domain[2]))
    vvec = qv.sel(lon=slice(domain[0], domain[1]), lat=slice(domain[3], domain[2]))

    finite = np.asarray(data.values)
    finite = finite[np.isfinite(finite)]
    vmax = max(250.0, float(np.nanpercentile(finite, 98))) if finite.size else 500.0
    levels = np.linspace(0, vmax, 16)

    fig = plt.figure(figsize=(15.8, 8.8))
    ax = fig.add_axes([0.045, 0.18, 0.91, 0.71], projection=ccrs.PlateCarree())
    ax.set_extent(domain, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#edf5f6", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f5f1e8", alpha=0.36, zorder=0.5)

    cf = ax.contourf(
        data.lon,
        data.lat,
        data,
        levels=levels,
        cmap="YlGnBu",
        extend="max",
        transform=ccrs.PlateCarree(),
        zorder=2,
    )
    cs = ax.contour(
        data.lon,
        data.lat,
        data,
        levels=levels[3::3],
        colors="#203238",
        linewidths=0.45,
        alpha=0.62,
        transform=ccrs.PlateCarree(),
        zorder=3,
    )
    ax.clabel(cs, inline=True, fontsize=7, fmt="%.0f")

    step_lat = max(1, int(len(data.lat) / 22))
    step_lon = max(1, int(len(data.lon) / 34))
    ax.quiver(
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

    fig.text(
        0.046,
        0.93,
        "Transporte de humedad - Pacifico, Sudamerica y Argentina",
        fontsize=17,
        weight="bold",
        color="#132021",
    )
    fig.text(0.955, 0.932, f"Fuente: {metadata['source']}", ha="right", fontsize=10, color="#44585a")
    fig.text(
        0.046,
        0.126,
        f"Init: {metadata.get('init') or 'no disponible'} | Validez: {metadata.get('valid') or 'no disponible'} | Niveles: {metadata['levels']} hPa",
        fontsize=10,
        color="#33484a",
    )
    fig.text(
        0.046,
        0.099,
        "Sombreado: magnitud IVT. Flechas: direccion del transporte integrado de vapor de agua.",
        fontsize=9.5,
        color="#33484a",
    )
    cax = fig.add_axes([0.16, 0.057, 0.68, 0.032])
    cbar = fig.colorbar(cf, cax=cax, orientation="horizontal")
    cbar.set_label("IVT aproximado (kg m-1 s-1)")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)
    print(f"Mapa de humedad generado: {output}")


def write_metadata(metadata: dict, source: Path, output: Path) -> None:
    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "image": "/public/maps/moisture_transport_latest.png",
        "product": metadata["title"],
        "source": metadata["source"],
        "init": metadata.get("init") or None,
        "valid": metadata.get("valid") or None,
        "levels": metadata.get("levels"),
        "kind": metadata.get("kind"),
        "sourceFile": str(source),
        "units": "kg m-1 s-1",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    output = Path(args.output).resolve()
    metadata_output = Path(args.metadata_output).resolve()
    if args.download_latest:
        try:
            source = download_latest_forecast(root, args.opendata_source, args.init)
        except Exception as exc:
            print(f"WARNING: no se pudo descargar un GRIB nuevo ({exc}). Uso el ultimo GRIB de humedad valido.")
            source = Path(args.source_file).resolve() if args.source_file else latest_source_file(root)
    else:
        source = Path(args.source_file).resolve() if args.source_file else latest_source_file(root)
    ds = open_grib(source)
    ivt, qu, qv, metadata = compute_ivt(ds)
    plot(ivt, qu, qv, metadata, output)
    write_metadata(metadata, source, metadata_output)


if __name__ == "__main__":
    main()
