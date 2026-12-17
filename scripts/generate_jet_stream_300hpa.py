#!/usr/bin/env python3
"""Generate a 300 hPa jet stream map from NOAA GFS 0.25 NOMADS data."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "public" / "maps" / "jet_stream_300hpa_latest.png"
DEFAULT_METADATA_OUTPUT = ROOT / "public" / "data" / "jet_stream_300hpa_latest.json"
DEFAULT_WORKDIR = ROOT / "work" / "jet_stream"
DOMAIN = (-180.0, -30.0, -60.0, 35.0)
NEA_DOMAIN = (-67.0, -42.0, -34.0, -15.0)
NOMADS_FILTER = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"
MS_TO_KT = 1.94384
MS_TO_KMH = 3.6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a South America 300 hPa jet stream map from NOAA GFS")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output PNG path")
    parser.add_argument("--metadata-output", default=str(DEFAULT_METADATA_OUTPUT), help="Output JSON metadata path")
    parser.add_argument("--workdir", default=str(DEFAULT_WORKDIR), help="Download/cache directory")
    parser.add_argument("--forecast-hour", type=int, default=6, help="GFS forecast hour, e.g. 6, 12, 24")
    parser.add_argument("--level", type=int, default=300, help="Pressure level in hPa")
    parser.add_argument("--units", choices=("kt", "kmh"), default="kmh", help="Wind speed units for plotting")
    parser.add_argument("--init", default="latest", help="GFS cycle as latest or YYYYMMDDHH/YYYY-MM-DDTHH")
    parser.add_argument("--max-cycle-lookback", type=int, default=12, help="Number of 6-hour cycles to try")
    return parser.parse_args()


def parse_init(value: str) -> datetime:
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    if len(cleaned) == 10 and cleaned.isdigit():
        dt = datetime.strptime(cleaned, "%Y%m%d%H").replace(tzinfo=timezone.utc)
    else:
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt = dt.astimezone(timezone.utc)
    cycle_hour = (dt.hour // 6) * 6
    return dt.replace(hour=cycle_hour, minute=0, second=0, microsecond=0)


def latest_cycle_candidates(init_arg: str, max_lookback: int) -> list[datetime]:
    if init_arg and init_arg.lower() != "latest":
        return [parse_init(init_arg)]
    now = datetime.now(timezone.utc)
    latest_hour = (now.hour // 6) * 6
    latest = now.replace(hour=latest_hour, minute=0, second=0, microsecond=0)
    return [latest - timedelta(hours=6 * offset) for offset in range(max_lookback)]


def gfs_url(init: datetime, forecast_hour: int, level: int) -> str:
    date = init.strftime("%Y%m%d")
    hour = init.strftime("%H")
    fhour = f"{forecast_hour:03d}"
    params = {
        "dir": f"/gfs.{date}/{hour}/atmos",
        "file": f"gfs.t{hour}z.pgrb2.0p25.f{fhour}",
        "lev_300_mb" if level == 300 else f"lev_{level}_mb": "on",
        "var_UGRD": "on",
        "var_VGRD": "on",
        "subregion": "",
        "leftlon": "180",
        "rightlon": "330",
        "toplat": "35",
        "bottomlat": "-60",
    }
    query = "&".join(f"{key}={value}" for key, value in params.items())
    return f"{NOMADS_FILTER}?{query}"


def cached_file(workdir: Path, init: datetime, forecast_hour: int, level: int) -> Path:
    return workdir / f"gfs_{init:%Y%m%d%H}_f{forecast_hour:03d}_{level}hpa_uv.grib2"


def download_url(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "VP200-Argentina-GFS-Jet/1.0"})
    with urlopen(request, timeout=120) as response:
        status = getattr(response, "status", 200)
        content_type = response.headers.get("Content-Type", "")
        if status != 200:
            raise HTTPError(url, status, f"HTTP {status}", response.headers, None)
        with tempfile.NamedTemporaryFile(delete=False, dir=target.parent, suffix=".tmp") as tmp:
            temp_path = Path(tmp.name)
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                tmp.write(chunk)
    if temp_path.stat().st_size < 1024 * 32:
        text = temp_path.read_text(encoding="utf-8", errors="ignore")
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(f"NOMADS no devolvio un GRIB valido ({content_type}): {text[:180]}")
    temp_path.replace(target)


def download_latest(workdir: Path, forecast_hour: int, level: int, init_arg: str, max_lookback: int) -> tuple[Path, datetime, str]:
    errors: list[str] = []
    for init in latest_cycle_candidates(init_arg, max_lookback):
        target = cached_file(workdir, init, forecast_hour, level)
        url = gfs_url(init, forecast_hour, level)
        if target.exists() and target.stat().st_size > 1024 * 32:
            print(f"Usando cache GFS: {target.name}")
            return target, init, url
        print(f"Intentando GFS NOMADS init {init:%Y-%m-%d %HZ}, f{forecast_hour:03d}, {level} hPa")
        try:
            download_url(url, target)
            print(f"Descarga GFS OK: {target}")
            return target, init, url
        except (HTTPError, URLError, TimeoutError, RuntimeError) as exc:
            errors.append(f"{init:%Y%m%d%H}: {exc}")
            print(f"WARNING: no disponible {init:%Y%m%d%H}: {exc}")
    cached = sorted(workdir.glob(f"gfs_*_f{forecast_hour:03d}_{level}hpa_uv.grib2"), key=lambda item: item.stat().st_mtime, reverse=True)
    if cached:
        fallback = cached[0]
        token = fallback.name.split("_")[1]
        return fallback, datetime.strptime(token, "%Y%m%d%H").replace(tzinfo=timezone.utc), "cache local"
    raise RuntimeError("No se pudo descargar GFS/NOMADS ni encontrar cache local valido.\n" + "\n".join(errors[-6:]))


def open_wind_dataset(path: Path, level: int) -> xr.Dataset:
    try:
        return xr.open_dataset(
            path,
            engine="cfgrib",
            backend_kwargs={"filter_by_keys": {"typeOfLevel": "isobaricInhPa", "level": level}, "indexpath": ""},
        )
    except Exception:
        return xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})


def coord_name(ds: xr.Dataset, names: tuple[str, ...]) -> str:
    for name in names:
        if name in ds.coords or name in ds.dims:
            return name
    raise ValueError(f"No se encontro coordenada compatible: {', '.join(names)}")


def variable_by_short_name(ds: xr.Dataset, short_name: str, fallbacks: tuple[str, ...]) -> str:
    for name, data in ds.data_vars.items():
        if str(data.attrs.get("GRIB_shortName", "")).lower() == short_name.lower():
            return name
    for name in fallbacks:
        if name in ds.data_vars:
            return name
    raise ValueError(f"No se encontro variable {short_name}. Variables disponibles: {', '.join(ds.data_vars)}")


def normalize_longitudes(data: xr.DataArray, lon_name: str) -> xr.DataArray:
    lon = data[lon_name]
    if float(lon.max()) > 180.0:
        data = data.assign_coords({lon_name: (((lon + 180.0) % 360.0) - 180.0)})
    return data.sortby(lon_name)


def prepare_component(data: xr.DataArray, lat_name: str, lon_name: str) -> xr.DataArray:
    data = normalize_longitudes(data.squeeze(), lon_name)
    if data[lat_name][0] > data[lat_name][-1]:
        data = data.sortby(lat_name)
    data = data.sel({lon_name: slice(DOMAIN[0], DOMAIN[1]), lat_name: slice(DOMAIN[2], DOMAIN[3])})
    return data.transpose(lat_name, lon_name)


def valid_time(ds: xr.Dataset, init: datetime, forecast_hour: int) -> datetime:
    if "valid_time" in ds.coords:
        value = ds["valid_time"].values
        if np.ndim(value) > 0:
            value = value.item()
        return datetime.fromisoformat(str(value)[:19]).replace(tzinfo=timezone.utc)
    return init + timedelta(hours=forecast_hour)


def jet_colormap() -> LinearSegmentedColormap:
    colors = [
        "#08111f",
        "#12386d",
        "#1d72b8",
        "#16a7c9",
        "#40c878",
        "#c8d941",
        "#ffd447",
        "#f8961e",
        "#e5383b",
        "#b5179e",
        "#6d28d9",
        "#f0abfc",
    ]
    return LinearSegmentedColormap.from_list("jet_stream_wind", colors, N=256)


def draw_labels(ax, domain: tuple[float, float, float, float] | None = None) -> None:
    labels = [
        ("Pacifico Sur", -145, -32, 12),
        ("Atlantico Sur", -47, -36, 12),
        ("Sudamerica", -66, -13, 12),
        ("Chile", -73, -31, 9),
        ("Argentina", -63, -38, 9),
        ("Patagonia", -70, -49, 9),
    ]
    for text, lon, lat, size in labels:
        # Solo etiquetas dentro del dominio: una etiqueta fuera del mapa agranda la figura al guardar con
        # bbox_inches="tight" (el mapa regional NEA quedaba chico dentro de un lienzo enorme).
        if domain is not None and not (domain[0] <= lon <= domain[1] and domain[2] <= lat <= domain[3]):
            continue
        ax.text(lon, lat, text, color="#dbeafe", fontsize=size, weight="bold", alpha=0.88,
                transform=ccrs.PlateCarree(), zorder=8, clip_on=True)


def plot_map(
    u: xr.DataArray,
    v: xr.DataArray,
    speed: xr.DataArray,
    units: str,
    init: datetime,
    valid: datetime,
    forecast_hour: int,
    level: int,
    output: Path,
    domain: tuple[float, float, float, float] = DOMAIN,
    regional: bool = False,
) -> None:
    lon_name = coord_name(speed.to_dataset(name="speed"), ("longitude", "lon"))
    lat_name = coord_name(speed.to_dataset(name="speed"), ("latitude", "lat"))
    lons = speed[lon_name].values
    lats = speed[lat_name].values
    speed_values = speed.values

    # El ancho de la figura sigue la proporcion del dominio: un dominio regional casi cuadrado en el lienzo
    # continental quedaba angosto y corrido, con una franja vacia a un costado.
    fig_h = 9.2
    ax_h_in = 0.720 * fig_h
    aspect = (domain[1] - domain[0]) / (domain[3] - domain[2])
    fig_w = min(14.6, max(9.0, ax_h_in * aspect / 0.91))
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#07111f")
    ax = fig.add_axes([0.045, 0.170, 0.91, 0.720], projection=ccrs.PlateCarree())
    ax.set_facecolor("#07111f")
    ax.set_extent(domain, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#07111f", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#111827", alpha=0.86, zorder=0.4)

    if units == "kt":
        levels = np.arange(40, 181, 10)
        contour_levels = np.arange(60, 181, 20)
        label = "Velocidad del viento a 300 hPa (kt)"
    else:
        levels = np.arange(75, 331, 15)
        contour_levels = np.arange(110, 331, 35)
        label = "Velocidad del viento a 300 hPa (km/h)"

    cf = ax.contourf(
        lons,
        lats,
        speed_values,
        levels=levels,
        cmap=jet_colormap(),
        extend="both",
        transform=ccrs.PlateCarree(),
        zorder=2,
    )
    cs = ax.contour(
        lons,
        lats,
        speed_values,
        levels=contour_levels,
        colors="#f8fafc",
        linewidths=0.65,
        alpha=0.78,
        transform=ccrs.PlateCarree(),
        zorder=3,
    )
    ax.clabel(cs, inline=True, fontsize=7.5, fmt="%d")

    step_y = max(1, math.ceil(len(lats) / (90 if not regional else 65)))
    step_x = max(1, math.ceil(len(lons) / (140 if not regional else 85)))
    lon_grid, lat_grid = np.meshgrid(lons[::step_x], lats[::step_y])
    ax.streamplot(
        lon_grid,
        lat_grid,
        u.values[::step_y, ::step_x],
        v.values[::step_y, ::step_x],
        color="#e0f2fe",
        linewidth=0.55,
        density=2.0,
        arrowsize=0.8,
        minlength=0.18,
        transform=ccrs.PlateCarree(),
        zorder=4,
    )

    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.75, edgecolor="#e5e7eb", alpha=0.9, zorder=6)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.55, edgecolor="#cbd5e1", alpha=0.78, zorder=6)
    gl = ax.gridlines(draw_labels=True, linewidth=0.35, linestyle="--", color="#94a3b8", alpha=0.42)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 8, "color": "#cbd5e1"}
    gl.ylabel_style = {"size": 8, "color": "#cbd5e1"}
    draw_labels(ax, domain)

    cax = fig.add_axes([0.19, 0.067, 0.62, 0.032])
    cbar = fig.colorbar(cf, cax=cax, orientation="horizontal")
    cbar.set_label(label, fontsize=10.5, color="#e5e7eb", labelpad=8)
    cbar.ax.xaxis.set_label_position("top")
    cbar.ax.tick_params(labelcolor="#e5e7eb", colors="#e5e7eb")
    cbar.outline.set_edgecolor("#94a3b8")

    title = "Corriente en chorro · NEA y sur de Brasil · 300 hPa" if regional else "Corriente en chorro · Sudamérica · 300 hPa"
    fig.text(0.045, 0.945, title, color="#f8fafc", fontsize=19, weight="bold")
    fig.text(
        0.045,
        0.915,
        f"GFS init {init:%Y-%m-%d %HZ} | Valid {valid:%Y-%m-%d %HZ} | f{forecast_hour:03d} | NOAA GFS 0.25 via NOMADS",
        color="#cbd5e1",
        fontsize=10.5,
    )
    fig.text(
        0.045,
        0.024,
        "Sombreado: velocidad del viento. Contornos: isotacas. Lineas con flecha: direccion del flujo a 300 hPa.",
        color="#cbd5e1",
        fontsize=9,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=210, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def write_metadata(
    metadata_output: Path,
    source_file: Path,
    source_url: str,
    init: datetime,
    valid: datetime,
    forecast_hour: int,
    level: int,
    units: str,
    output: Path,
) -> None:
    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "image": "/public/maps/jet_stream_300hpa_latest.png",
        "product": f"Upper-level jet stream forecast - {level} hPa",
        "source": "NOAA GFS 0.25 via NOMADS",
        "sourceUrl": source_url,
        "sourceFile": str(source_file),
        "init": init.isoformat(),
        "valid": valid.isoformat(),
        "forecastHour": forecast_hour,
        "level": level,
        "units": units,
        "domain": {"lonMin": DOMAIN[0], "lonMax": DOMAIN[1], "latMin": DOMAIN[2], "latMax": DOMAIN[3]},
        "output": str(output),
    }
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output = Path(args.output).resolve()
    metadata_output = Path(args.metadata_output).resolve()
    workdir = Path(args.workdir).resolve()
    source_file, init, url = download_latest(workdir, args.forecast_hour, args.level, args.init, args.max_cycle_lookback)

    print(f"Leyendo viento GFS 300 hPa: {source_file}")
    ds = open_wind_dataset(source_file, args.level)
    lat_name = coord_name(ds, ("latitude", "lat"))
    lon_name = coord_name(ds, ("longitude", "lon"))
    u_name = variable_by_short_name(ds, "u", ("u", "ugrd", "UGRD"))
    v_name = variable_by_short_name(ds, "v", ("v", "vgrd", "VGRD"))
    u = prepare_component(ds[u_name], lat_name, lon_name)
    v = prepare_component(ds[v_name], lat_name, lon_name)
    speed_ms = np.sqrt(u**2 + v**2)
    speed = speed_ms * (MS_TO_KT if args.units == "kt" else MS_TO_KMH)
    valid = valid_time(ds, init, args.forecast_hour)

    plot_map(u, v, speed, args.units, init, valid, args.forecast_hour, args.level, output)
    write_metadata(metadata_output, source_file, url, init, valid, args.forecast_hour, args.level, args.units, output)
    regional_output = output.with_name("jet_stream_300hpa_nea_latest.png")
    lat_slice = slice(NEA_DOMAIN[2], NEA_DOMAIN[3]) if u[lat_name][0] <= u[lat_name][-1] else slice(NEA_DOMAIN[3], NEA_DOMAIN[2])
    regional_u = u.sel({lon_name: slice(NEA_DOMAIN[0], NEA_DOMAIN[1]), lat_name: lat_slice})
    regional_v = v.sel({lon_name: slice(NEA_DOMAIN[0], NEA_DOMAIN[1]), lat_name: lat_slice})
    regional_speed = speed.sel({lon_name: slice(NEA_DOMAIN[0], NEA_DOMAIN[1]), lat_name: lat_slice})
    plot_map(regional_u, regional_v, regional_speed, args.units, init, valid, args.forecast_hour, args.level, regional_output, NEA_DOMAIN, regional=True)
    regional_meta = metadata_output.with_name("jet_stream_300hpa_nea_latest.json")
    write_metadata(regional_meta, source_file, url, init, valid, args.forecast_hour, args.level, args.units, regional_output)
    regional_payload = json.loads(regional_meta.read_text(encoding="utf-8"))
    regional_payload["image"] = "/public/maps/jet_stream_300hpa_nea_latest.png"
    regional_payload["domain"] = {"lonMin": NEA_DOMAIN[0], "lonMax": NEA_DOMAIN[1], "latMin": NEA_DOMAIN[2], "latMax": NEA_DOMAIN[3]}
    regional_meta.write_text(json.dumps(regional_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Mapa jet stream generado: {output}")
    print(f"Metadata jet stream generada: {metadata_output}")
    print(f"Mapa jet regional generado: {regional_output}")


if __name__ == "__main__":
    main()
