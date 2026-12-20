#!/usr/bin/env python3
"""Modulo "¿De dónde viene la humedad que puede producir lluvia en Resistencia?".

Incorporado el 2026-11-18 (tercer prompt multiagente).

Datos: NOAA GFS 0,5° via NOMADS (filter_gfs_0p50.pl), analisis f000 de los ultimos ciclos (72 h) y pronostico
del ultimo ciclo (+6 a +48 h). Variables en niveles isobaricos 1000-500 hPa (u, v, omega, q, T, gh, RH),
PRMSL, PWAT, orografia y APCP.

Productos:
1. Animacion "Origen y transporte de humedad hacia Resistencia — Evolución sinóptica" (Sudamerica y NEA).
2. "¿Por dónde pasó el aire húmedo antes de llegar a Resistencia?" (trayectorias retrogradas cinematicas 3D).
3. Animacion "Avance del frente frío e interacción con la humedad sobre el NEA".
4. "Estructura vertical de la atmósfera durante el ingreso del frente" (corte vertical).
5. Interpretacion sinoptica automatica basada en reglas verificables.

Limitaciones explicitas:
- Las trayectorias son cinematicas (u, v, omega) con campos cada 6 h a 0,5°; no son HYSPLIT ni FLEXPART.
- Los aumentos de humedad especifica a lo largo de las trayectorias son un indicador de posible captacion,
  no una atribucion cuantitativa de fuentes de evaporacion.
- Los frentes se detectan algoritmicamente (parametro frontal termico sobre theta-e en 850 hPa) y no equivalen
  a un analisis sinoptico oficial.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import tempfile
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WORKDIR = ROOT / "work" / "humedad_resistencia"
MAPS = ROOT / "public" / "maps"
OUT_JSON = ROOT / "public" / "data" / "moisture_origin_latest.json"
FILTER = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p50.pl"
USER_AGENT = "VP200-Argentina-moisture-origin/1.0"

RES_LAT, RES_LON = -27.45, -58.99
LEVELS = [1000, 975, 950, 925, 900, 850, 800, 750, 700, 650, 600, 550, 500]
DOMAIN = (270, 335, -50, 10)          # lon E (0-360), lat
ARRIVAL_AGL = [500, 1500, 3000]       # m sobre el suelo
BACK_HOURS = 72
FCST_HOURS = list(range(6, 49, 6))
ANALYSIS_FRAMES_H = 48                # horas de analisis mostradas en las animaciones
R_EARTH = 6.371e6
G = 9.80665

# Deteccion frontal (Hewson 1998, parametro frontal termico sobre theta-e 850 hPa).
FRONT_SMOOTH_SIGMA = 2.0              # puntos de grilla (0,5° -> ~1°)
FRONT_GRAD_MIN = 3.0                  # K / 100 km
FRONT_MIN_LENGTH_KM = 400.0
FRONT_ADVECTION_MS = 1.5              # componente del viento normal al frente para tipificar
FRONT_MAX_OROG_M = 1000.0             # se excluye terreno alto (850 hPa bajo la superficie)

LEVEL_COLORS = {500: "#b45309", 1500: "#0f766e", 3000: "#6d28d9"}


# =========================================================================== descarga

def gfs_url(init: datetime, fh: int) -> str:
    levels = "&".join(f"lev_{lev}_mb=on" for lev in LEVELS)
    return (f"{FILTER}?dir=%2Fgfs.{init:%Y%m%d}%2F{init:%H}%2Fatmos&file=gfs.t{init:%H}z.pgrb2full.0p50.f{fh:03d}&{levels}"
            "&lev_mean_sea_level=on&lev_surface=on&lev_entire_atmosphere_%5C%28considered_as_a_single_layer%5C%29=on"
            "&var_UGRD=on&var_VGRD=on&var_VVEL=on&var_SPFH=on&var_TMP=on&var_HGT=on&var_RH=on&var_PRMSL=on&var_PWAT=on&var_APCP=on"
            f"&subregion=&leftlon={DOMAIN[0]}&rightlon={DOMAIN[1]}&toplat={DOMAIN[3]}&bottomlat={DOMAIN[2]}")


def cache_path(workdir: Path, init: datetime, fh: int) -> Path:
    return workdir / f"gfs050_{init:%Y%m%d%H}_f{fh:03d}.grib2"


def download(url: str, target: Path, timeout: int) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=timeout) as response:
        data = response.read()
    if len(data) < 200_000 or data[:4] != b"GRIB":
        raise RuntimeError(f"NOMADS no devolvió un GRIB válido ({len(data)} bytes)")
    with tempfile.NamedTemporaryFile(delete=False, dir=target.parent, suffix=".tmp") as tmp:
        tmp.write(data)
    os.replace(tmp.name, target)


def get_file(workdir: Path, init: datetime, fh: int, timeout: int, offline: bool, log: list) -> Path | None:
    target = cache_path(workdir, init, fh)
    if target.exists() and target.stat().st_size > 200_000:
        return target
    if offline:
        return None
    try:
        download(gfs_url(init, fh), target, timeout)
        log.append(f"descargado {target.name}")
        return target
    except (HTTPError, URLError, TimeoutError, RuntimeError, OSError) as exc:
        log.append(f"no disponible {init:%Y%m%d%H} f{fh:03d}: {exc}")
        return None


def find_latest_cycle(workdir: Path, timeout: int, offline: bool, log: list) -> datetime | None:
    now = datetime.now(timezone.utc)
    base = now.replace(hour=(now.hour // 6) * 6, minute=0, second=0, microsecond=0)
    for k in range(0, 6):
        init = base - timedelta(hours=6 * k)
        # el ciclo se considera completo para este modulo si estan el analisis y el ultimo plazo usado
        if get_file(workdir, init, 0, timeout, offline, log) and get_file(workdir, init, FCST_HOURS[-1], timeout, offline, log):
            return init
    return None


# =========================================================================== lectura GRIB

def open_group(path: Path, keys: dict):
    import xarray as xr
    try:
        return xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": "", "filter_by_keys": keys})
    except Exception:  # noqa: BLE001
        return None


def precip_bucket(path: Path, fh: int) -> tuple[np.ndarray | None, str | None]:
    """APCP (mm) del intervalo de 6 h que termina en fh, leido mensaje por mensaje con eccodes.

    Los archivos GFS traen dos acumulados (p. ej. 6-12 y 0-12 h); cfgrib los fusiona sin indicar cual es,
    por eso se selecciona explicitamente startStep/endStep. Devuelve el campo orientado de sur a norte."""
    import eccodes
    found = {}
    with open(path, "rb") as fh_file:
        while True:
            h = eccodes.codes_grib_new_from_file(fh_file)
            if h is None:
                break
            try:
                if eccodes.codes_get(h, "shortName") == "tp" and eccodes.codes_get(h, "stepType") == "accum":
                    a, b = int(eccodes.codes_get(h, "startStep")), int(eccodes.codes_get(h, "endStep"))
                    nj, ni = eccodes.codes_get(h, "Nj"), eccodes.codes_get(h, "Ni")
                    vals = eccodes.codes_get_values(h).reshape(nj, ni)
                    if eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees") > eccodes.codes_get(h, "latitudeOfLastGridPointInDegrees"):
                        vals = vals[::-1]
                    found[(a, b)] = vals.astype("float32")
            finally:
                eccodes.codes_release(h)
    if (fh - 6, fh) in found:
        return found[(fh - 6, fh)], f"{fh - 6}-{fh} h"
    if (0, fh) in found and (0, fh - 6) in found:
        return found[(0, fh)] - found[(0, fh - 6)], f"{fh - 6}-{fh} h"
    return None, ";".join(f"{a}-{b}" for a, b in sorted(found)) or None


def read_frame(path: Path, fh: int) -> dict:
    iso = open_group(path, {"typeOfLevel": "isobaricInhPa"})
    if iso is None:
        raise RuntimeError(f"{path.name}: sin niveles isobáricos")
    iso = iso.sortby("latitude").sel(isobaricInhPa=LEVELS)
    frame = {
        "lat": iso["latitude"].values.astype("float64"),
        "lon": iso["longitude"].values.astype("float64") - 360.0,
    }
    names = {"u": "u", "v": "v", "w": "w", "q": "q", "t": "t", "gh": "gh", "r": "r"}
    for key, var in names.items():
        if var not in iso:
            raise RuntimeError(f"{path.name}: falta {var}")
        frame[key] = iso[var].values.astype("float32")
    frame["valid"] = datetime.fromtimestamp(int(iso["valid_time"].values.astype("datetime64[s]").astype(int)), timezone.utc)
    frame["init"] = datetime.fromtimestamp(int(iso["time"].values.astype("datetime64[s]").astype(int)), timezone.utc)
    msl = open_group(path, {"typeOfLevel": "meanSea"})
    frame["mslp"] = (msl.sortby("latitude")[list(msl.data_vars)[0]].values / 100.0).astype("float32") if msl is not None and msl.data_vars else None
    pw = open_group(path, {"typeOfLevel": "atmosphereSingleLayer"})
    frame["pwat"] = pw.sortby("latitude")["pwat"].values.astype("float32") if pw is not None and "pwat" in pw else None
    sf = open_group(path, {"typeOfLevel": "surface", "shortName": "orog"})
    if sf is None or "orog" not in sf:
        sf = open_group(path, {"typeOfLevel": "surface", "shortName": "gh"})
    frame["orog"] = sf.sortby("latitude")[list(sf.data_vars)[0]].values.astype("float32") if sf is not None and sf.data_vars else None
    frame["precip"], frame["precipRange"] = (None, None)
    if fh > 0:
        pr, rng = precip_bucket(path, fh)
        if pr is not None and pr.shape == (len(frame["lat"]), len(frame["lon"])):
            frame["precip"] = np.clip(pr, 0, None)
        elif pr is not None:
            print(f"WARNING: APCP con grilla inesperada en {path.name}: {pr.shape}")
        frame["precipRange"] = rng
    return frame


# =========================================================================== diagnosticos

def theta_e(t_k: np.ndarray, q: np.ndarray, p_hpa) -> np.ndarray:
    """Temperatura potencial equivalente (Bolton, 1980)."""
    q = np.clip(q, 1e-7, 0.05)
    r = q / (1 - q)
    e = np.clip(q * p_hpa / (0.622 + 0.378 * q), 1e-4, None)
    tl = 2840.0 / (3.5 * np.log(t_k) - np.log(e) - 4.805) + 55.0
    return t_k * (1000.0 / p_hpa) ** (0.2854 * (1 - 0.28 * r)) * np.exp((3.376 / tl - 0.00254) * 1000 * r * (1 + 0.81 * r))


def grad(field: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dy = np.deg2rad(lat[1] - lat[0]) * R_EARTH
    dx = np.deg2rad(lon[1] - lon[0]) * R_EARTH * np.cos(np.deg2rad(lat))[:, None]
    gy, gx = np.gradient(field, axis=(0, 1))
    return gx / dx, gy / dy


def ivt(frame: dict) -> tuple[np.ndarray, np.ndarray]:
    p = np.array(LEVELS, dtype="float64") * 100.0
    q, u, v, gh = frame["q"], frame["u"], frame["v"], frame["gh"]
    if frame.get("orog") is not None:
        mask = gh >= frame["orog"][None, :, :]
        q = np.where(mask, q, 0.0)
    trap = getattr(np, "trapezoid", None) or np.trapz
    # p decrece con el indice (1000 -> 500): el trapecio sobre x decreciente da el signo opuesto
    qu = -trap(q * u, x=p, axis=0) / G
    qv = -trap(q * v, x=p, axis=0) / G
    return qu, qv


def mfc850(frame: dict) -> np.ndarray:
    k = LEVELS.index(850)
    q, u, v = frame["q"][k].astype("float64"), frame["u"][k], frame["v"][k]
    fx, _ = grad(q * u, frame["lat"], frame["lon"])
    _, fy = grad(q * v, frame["lat"], frame["lon"])
    return -(fx + fy) * 1000 * 86400  # g kg-1 dia-1


def detect_fronts(frame: dict) -> list[dict]:
    k = LEVELS.index(850)
    lat, lon = frame["lat"], frame["lon"]
    the = gaussian_filter(theta_e(frame["t"][k].astype("float64"), frame["q"][k].astype("float64"), 850.0), FRONT_SMOOTH_SIGMA)
    gx, gy = grad(the, lat, lon)
    mag = np.hypot(gx, gy)
    nx, ny = gx / np.maximum(mag, 1e-12), gy / np.maximum(mag, 1e-12)
    mx, my = grad(mag, lat, lon)
    tfp = -(mx * nx + my * ny)
    tx, ty = grad(tfp, lat, lon)
    lat_ok = ((lat >= -48) & (lat <= -10))[:, None]
    mask = (mag * 1e5 >= FRONT_GRAD_MIN) & ((tx * nx + ty * ny) > 0) & lat_ok
    if frame.get("orog") is not None:
        # sobre terreno alto el nivel de 850 hPa queda bajo la superficie: los gradientes son topograficos, no frontales
        mask &= gaussian_filter(frame["orog"].astype("float64"), FRONT_SMOOTH_SIGMA) < FRONT_MAX_OROG_M
    field = np.where(mask, tfp, np.nan)
    u, v = frame["u"][k], frame["v"][k]
    fig, ax = plt.subplots()
    cs = ax.contour(lon, lat, field, levels=[0.0])
    plt.close(fig)
    fronts = []
    lon_axis, lat_axis = lon, lat
    for path in cs.allsegs[0]:
        if len(path) < 4:
            continue
        pts = np.asarray(path)
        seg_km = np.sum(haversine(pts[:-1, 1], pts[:-1, 0], pts[1:, 1], pts[1:, 0]))
        if seg_km < FRONT_MIN_LENGTH_KM:
            continue
        ii = np.clip(np.searchsorted(lat_axis, pts[:, 1]), 0, len(lat_axis) - 1)
        jj = np.clip(np.searchsorted(lon_axis, pts[:, 0]), 0, len(lon_axis) - 1)
        vn = u[ii, jj] * nx[ii, jj] + v[ii, jj] * ny[ii, jj]  # >0: viento hacia el lado calido (avance de aire frio)
        med = float(np.median(vn))
        ftype = "frío" if med >= FRONT_ADVECTION_MS else "cálido" if med <= -FRONT_ADVECTION_MS else "estacionario"
        fronts.append({"lon": pts[:, 0].tolist(), "lat": pts[:, 1].tolist(), "type": ftype, "lengthKm": float(seg_km),
                       "normalX": float(np.median(nx[ii, jj])), "normalY": float(np.median(ny[ii, jj])), "vnMedian": med,
                       "gradMax": float(np.nanmax(mag[ii, jj]) * 1e5)})
    return fronts


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.deg2rad, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH / 1000 * np.arcsin(np.sqrt(a))


def compass(dx: float, dy: float) -> str:
    """Direccion hacia la que apunta el vector (dx este, dy norte)."""
    ang = (math.degrees(math.atan2(dx, dy)) + 360) % 360
    names = ["norte", "noreste", "este", "sureste", "sur", "suroeste", "oeste", "noroeste"]
    return names[int((ang + 22.5) // 45) % 8]


def wind_from(u: float, v: float) -> str:
    return compass(-u, -v)


# =========================================================================== trayectorias

class WindField:
    """Interpolacion lineal en tiempo, log(p), latitud y longitud de los analisis GFS."""

    def __init__(self, frames: list[dict]):
        self.t = np.array([f["valid"].timestamp() for f in frames])
        self.lat, self.lon = frames[0]["lat"], frames[0]["lon"]
        self.lp = np.log(np.array(LEVELS[::-1], dtype="float64"))  # ascendente
        self.vars = {}
        for key in ("u", "v", "w", "q", "t", "gh", "r"):
            arr = np.stack([f[key][::-1] for f in frames]).astype("float64")
            self.vars[key] = RegularGridInterpolator((self.t, self.lp, self.lat, self.lon), arr, bounds_error=False, fill_value=np.nan)
        self.orog = frames[-1].get("orog")

    def sample(self, key: str, t: float, p: float, lat: float, lon: float) -> float:
        return float(self.vars[key]([[t, math.log(p), lat, lon]])[0])


def arrival_pressure(frame: dict, agl: float) -> float:
    lat, lon = frame["lat"], frame["lon"]
    i, j = int(np.argmin(abs(lat - RES_LAT))), int(np.argmin(abs(lon - RES_LON)))
    zs = float(frame["orog"][i, j]) if frame.get("orog") is not None else 50.0
    z = frame["gh"][:, i, j].astype("float64")
    target = zs + agl
    lp = np.log(np.array(LEVELS, dtype="float64"))
    return float(np.exp(np.interp(target, z, lp)))


def integrate_back(field: WindField, t0: float, lat0: float, lon0: float, p0: float, hours: int, dt: float = 900.0) -> list[dict]:
    """Esquema de Petterssen (predictor-corrector) hacia atras, paso 15 min, salida horaria."""
    out = []
    lat, lon, p, t = lat0, lon0, p0, t0
    steps = int(hours * 3600 / dt)
    flags = []

    def vel(t_, p_, la, lo):
        return (field.sample("u", t_, p_, la, lo), field.sample("v", t_, p_, la, lo), field.sample("w", t_, p_, la, lo) / 100.0)

    def advance(la, lo, p_, u, v, w, h):
        la2 = la + math.degrees(v * h / R_EARTH)
        lo2 = lo + math.degrees(u * h / (R_EARTH * math.cos(math.radians(la))))
        return la2, lo2, p_ + w * h

    for n in range(steps + 1):
        if n % int(3600 / dt) == 0:
            rec = {"hour": -n * dt / 3600, "lat": lat, "lon": lon, "p": p}
            for key in ("q", "t", "gh", "r"):
                rec[key] = field.sample(key, t, p, lat, lon)
            out.append(rec)
        if n == steps:
            break
        u1, v1, w1 = vel(t, p, lat, lon)
        if any(math.isnan(x) for x in (u1, v1, w1)):
            flags.append("sale del dominio o del período de datos")
            break
        la_g, lo_g, p_g = advance(lat, lon, p, u1, v1, w1, -dt)
        p_g = min(max(p_g, 500.0), 1000.0)
        u2, v2, w2 = vel(t - dt, p_g, la_g, lo_g)
        if any(math.isnan(x) for x in (u2, v2, w2)):
            flags.append("sale del dominio o del período de datos")
            break
        lat, lon, p = advance(lat, lon, p, (u1 + u2) / 2, (v1 + v2) / 2, (w1 + w2) / 2, -dt)
        if p > 1000.0 or p < 500.0:
            flags.append("alcanza el límite vertical de los datos (1000 o 500 hPa)")
        p = min(max(p, 500.0), 1000.0)
        t -= dt
    if flags:
        out[-1]["flag"] = flags[0]
    return out


# =========================================================================== regiones

_REGIONS = None


def load_regions():
    global _REGIONS
    if _REGIONS is not None:
        return _REGIONS
    _REGIONS = []
    try:
        import cartopy.io.shapereader as shpreader
        from shapely.prepared import prep
        names = {"Brazil": "Brasil", "Bolivia": "Bolivia", "Paraguay": "Paraguay", "Argentina": "Argentina", "Uruguay": "Uruguay",
                 "Peru": "Perú", "Chile": "Chile", "Colombia": "Colombia", "Venezuela": "Venezuela", "Ecuador": "Ecuador",
                 "Guyana": "Guyana", "Suriname": "Surinam", "France": "Guayana Francesa"}
        reader = shpreader.Reader(shpreader.natural_earth(resolution="50m", category="cultural", name="admin_0_countries"))
        for rec in reader.records():
            name = rec.attributes.get("NAME_EN") or rec.attributes.get("NAME")
            if name in names:
                _REGIONS.append((names[name], prep(rec.geometry)))
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: sin límites de países ({exc}); se usarán solo coordenadas.")
    return _REGIONS


def region_name(lat: float, lon: float) -> str:
    from shapely.geometry import Point
    regions = load_regions()
    pt = Point(lon, lat)
    for name, geom in regions:
        if geom.contains(pt):
            if name in ("Brasil", "Bolivia", "Perú", "Colombia", "Ecuador", "Venezuela") and lat > -16 and lon < -44:
                return f"Amazonia (aprox.; {name})"
            if name == "Argentina":
                return "norte de Argentina" if lat > -32 else "centro de Argentina"
            if name == "Brasil":
                return "sur de Brasil" if lat < -22 else "centro-oeste de Brasil" if lon < -48 else "sudeste de Brasil"
            return name
    if not regions:
        return f"{abs(lat):.0f}°S {abs(lon):.0f}°O"
    return "océano Atlántico" if lon > -70 else "océano Pacífico"


# =========================================================================== graficos

INK, MUTED, GRID = "#132021", "#5d6e70", "#cddada"


def map_axes(fig, pos, extent):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    ax = fig.add_subplot(pos, projection=ccrs.PlateCarree())
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    try:
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.7, edgecolor="#334155")
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.5, edgecolor="#475569")
    except Exception:  # noqa: BLE001
        pass
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color=GRID, alpha=0.7)
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {"size": 7, "color": MUTED}
    return ax


def draw_fronts(ax, fronts, transform, size_deg: float = 0.55):
    """Lineas frontales con simbolos convencionales (poligonos) orientados en el sentido de avance del frente."""
    for fr in fronts:
        color = {"frío": "#1d4ed8", "cálido": "#dc2626", "estacionario": "#7c3aed"}[fr["type"]]
        ls = "-" if fr["type"] != "estacionario" else "--"
        lon, lat = np.asarray(fr["lon"]), np.asarray(fr["lat"])
        ax.plot(lon, lat, color=color, linewidth=2.2, linestyle=ls, transform=transform, zorder=6)
        if fr["type"] not in ("frío", "cálido") or len(lon) < 5:
            continue
        idx = np.linspace(2, len(lon) - 3, max(2, int(fr["lengthKm"] // 300))).astype(int)
        for k in idx:
            coslat = math.cos(math.radians(lat[k]))
            tx, ty = (lon[k + 1] - lon[k - 1]) * coslat, lat[k + 1] - lat[k - 1]
            tn = math.hypot(tx, ty) or 1.0
            tx, ty = tx / tn, ty / tn
            nx, ny = -ty, tx  # perpendicular local
            if nx * fr["normalX"] + ny * fr["normalY"] < 0:  # normal hacia el lado calido
                nx, ny = -nx, -ny
            if fr["type"] == "cálido":  # convencion: los simbolos apuntan en el sentido de avance (frio: hacia el aire calido; calido: hacia el aire frio)
                nx, ny = -nx, -ny
            h = size_deg
            if fr["type"] == "frío":
                xs = [lon[k] - tx * h / 2 / coslat, lon[k] + tx * h / 2 / coslat, lon[k] + nx * h / coslat]
                ys = [lat[k] - ty * h / 2, lat[k] + ty * h / 2, lat[k] + ny * h]
            else:
                ang = np.linspace(0, math.pi, 9)
                xs = [lon[k] + (math.cos(a) * tx + math.sin(a) * nx) * h / 2 / coslat for a in ang]
                ys = [lat[k] + (math.cos(a) * ty + math.sin(a) * ny) * h / 2 for a in ang]
            ax.fill(xs, ys, color=color, transform=transform, zorder=7)


def mark_resistencia(ax, transform, size=110):
    ax.scatter([RES_LON], [RES_LAT], marker="*", s=size, color="#facc15", edgecolor="#111827", linewidth=0.9, transform=transform, zorder=9)
    ax.text(RES_LON + 0.4, RES_LAT - 0.2, "Resistencia", fontsize=8, weight="bold", transform=transform, zorder=9,
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "alpha": 0.8, "edgecolor": "none"})


def fig_to_image(fig) -> Image.Image:
    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig.savefig(buf, format="png", dpi=150, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_gif(images: list[Image.Image], path: Path, duration: int = 900):
    if not images:
        raise RuntimeError("animación sin cuadros")
    base = images[0].size
    images = [im.resize(base) if im.size != base else im for im in images]
    pal = [im.convert("P", palette=Image.ADAPTIVE, colors=255) for im in images]
    tmp = path.with_name(path.stem + ".tmp.gif")
    pal[0].save(tmp, save_all=True, append_images=pal[1:], duration=duration, loop=0, optimize=True)
    os.replace(tmp, path)


def save_png(fig, path: Path):
    tmp = path.with_name(path.stem + ".tmp.png")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig.savefig(tmp, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    os.replace(tmp, path)


def synoptic_frame(frame, kind, init, fronts, trajs, extent, title_suffix, t0):
    import cartopy.crs as ccrs
    pc = ccrs.PlateCarree()
    fig = plt.figure(figsize=(10.5, 9.0) if extent[1] - extent[0] > 30 else (9.5, 8.6))
    ax = map_axes(fig, 111, extent)
    lat, lon = frame["lat"], frame["lon"]
    if frame.get("pwat") is not None:
        cf = ax.pcolormesh(lon, lat, frame["pwat"], cmap="YlGnBu", vmin=0, vmax=70, shading="auto", transform=pc, alpha=0.9)
        cb = fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.05, fraction=0.035, aspect=40)
        cb.set_label("Agua precipitable total (mm) · GFS", fontsize=8)
    k = LEVELS.index(850)
    stride = 4 if extent[1] - extent[0] > 30 else 2
    sl = (slice(None, None, stride), slice(None, None, stride))
    try:
        ax.streamplot(lon, lat, frame["u"][k], frame["v"][k], density=1.3 if stride == 4 else 1.0, color="#64748b", linewidth=0.6, arrowsize=0.7, transform=pc, zorder=3)
    except Exception:  # noqa: BLE001
        pass
    qu, qv = ivt(frame)
    mag = np.hypot(qu, qv)
    keep = mag[sl] >= 150
    lon2, lat2 = np.meshgrid(lon, lat)
    ax.quiver(lon2[sl][keep], lat2[sl][keep], qu[sl][keep], qv[sl][keep], color="#7c2d12", scale=9000 if stride == 4 else 7000, width=0.0028, transform=pc, zorder=5)
    draw_fronts(ax, fronts, pc, 0.9 if extent[1] - extent[0] > 30 else 0.45)
    if kind == "análisis" and trajs:
        hours_back = (t0 - frame["valid"]).total_seconds() / 3600
        for agl, tr in trajs.items():
            pts = tr["central"]
            ax.plot([p["lon"] for p in pts], [p["lat"] for p in pts], color=LEVEL_COLORS[agl], linewidth=1.0, alpha=0.45, transform=pc, zorder=6)
            match = [p for p in pts if abs(-p["hour"] - hours_back) < 0.01]
            if match:
                ax.scatter([match[0]["lon"]], [match[0]["lat"]], s=46, color=LEVEL_COLORS[agl], edgecolor="white", transform=pc, zorder=8,
                           label=f"Parcela que llega a {agl} m s.n.s.")
        if any(True for _ in trajs):
            ax.legend(loc="lower left", fontsize=7, framealpha=0.85)
    mark_resistencia(ax, pc)
    valid = frame["valid"]
    tag = "Análisis GFS (f000)" if kind == "análisis" else f"Pronóstico GFS +{int((valid - init).total_seconds() // 3600)} h"
    ax.set_title(f"Origen y transporte de humedad hacia Resistencia — Evolución sinóptica{title_suffix}\n"
                 f"Válido {valid:%d/%m/%Y %H} UTC · {tag} · ciclo {frame['init']:%d/%m %H}Z", fontsize=10, loc="left")
    fig.text(0.02, 0.012, "Sombreado: agua precipitable (mm). Líneas grises: viento en 850 hPa. Flechas marrones: transporte integrado de vapor 1000–500 hPa "
             "(IVT ≥ 150 kg m⁻¹ s⁻¹). Líneas de frente: detección algorítmica (θe 850 hPa), no análisis oficial. Puntos de color: posición estimada de "
             "las parcelas de las trayectorias retrógradas (solo en cuadros de análisis).", fontsize=6.6, color=MUTED, wrap=True)
    return fig_to_image(fig)


def front_frame(frame, kind, init, fronts, extent):
    import cartopy.crs as ccrs
    pc = ccrs.PlateCarree()
    fig = plt.figure(figsize=(10, 8.8))
    ax = map_axes(fig, 111, extent)
    lat, lon = frame["lat"], frame["lon"]
    k = LEVELS.index(850)
    t850 = frame["t"][k] - 273.15
    cf = ax.contourf(lon, lat, t850, levels=np.arange(-6, 31, 2), cmap="RdYlBu_r", extend="both", transform=pc, alpha=0.85)
    cb = fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.05, fraction=0.035, aspect=40)
    cb.set_label("Temperatura en 850 hPa (°C) · GFS", fontsize=8)
    if frame.get("mslp") is not None:
        cs = ax.contour(lon, lat, gaussian_filter(frame["mslp"], 1), levels=np.arange(980, 1040, 4), colors="#111827", linewidths=0.8, transform=pc)
        ax.clabel(cs, fontsize=6.5, fmt="%d")
    conv = gaussian_filter(mfc850(frame), 1.5)
    ax.contour(lon, lat, conv, levels=[10, 20, 40], colors="#15803d", linewidths=[0.8, 1.2, 1.6], transform=pc)
    if frame.get("precip") is not None:
        pr = np.where(frame["precip"] >= 1, frame["precip"], np.nan)
        pcf = ax.contourf(lon, lat, pr, levels=[1, 5, 10, 25, 50, 100], colors=["#bbf7d0", "#4ade80", "#16a34a", "#166534", "#7e22ce"], alpha=0.55, transform=pc)
        cb2 = fig.colorbar(pcf, ax=ax, orientation="vertical", pad=0.02, fraction=0.03)
        cb2.set_label(f"Precipitación pronosticada GFS (mm, {frame.get('precipRange')})", fontsize=7.5)
    stride = 3
    sl = (slice(None, None, stride), slice(None, None, stride))
    lon2, lat2 = np.meshgrid(lon, lat)
    ax.barbs(lon2[sl], lat2[sl], frame["u"][k][sl] * 1.944, frame["v"][k][sl] * 1.944, length=4.5, linewidth=0.5, color="#334155", transform=pc)
    draw_fronts(ax, fronts, pc)
    mark_resistencia(ax, pc)
    valid = frame["valid"]
    tag = "Análisis GFS (f000)" if kind == "análisis" else f"Pronóstico GFS +{int((valid - init).total_seconds() // 3600)} h"
    ax.set_title(f"Avance del frente frío e interacción con la humedad sobre el NEA\nVálido {valid:%d/%m/%Y %H} UTC · {tag} · ciclo {frame['init']:%d/%m %H}Z", fontsize=10, loc="left")
    fig.text(0.02, 0.012, "Sombreado: T 850 hPa. Isobaras: presión a nivel del mar (hPa). Barbas: viento 850 hPa (kt). Verde: convergencia del flujo de humedad en 850 hPa "
             "(10/20/40 g kg⁻¹ día⁻¹; diagnóstico, no lluvia). Relleno verde-violeta: precipitación pronosticada (solo cuadros de pronóstico). "
             "Frentes: detección algorítmica (θe 850 hPa) — azul con triángulos: frío; rojo: cálido; violeta discontinuo: estacionario.", fontsize=6.6, color=MUTED, wrap=True)
    return fig_to_image(fig)


def trajectory_chart(trajs, t0, path):
    import cartopy.crs as ccrs
    pc = ccrs.PlateCarree()
    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], hspace=0.32, wspace=0.12)
    allpts = [p for tr in trajs.values() for p in tr["central"]]
    lons = [p["lon"] for p in allpts] + [RES_LON]
    lats = [p["lat"] for p in allpts] + [RES_LAT]
    extent = [min(lons) - 4, max(lons) + 4, min(lats) - 3, max(lats) + 3]
    ax = map_axes(fig, gs[:, 0], extent)
    sc = None
    for agl, tr in trajs.items():
        for off in tr["offsets"]:
            ax.plot([p["lon"] for p in off], [p["lat"] for p in off], color=LEVEL_COLORS[agl], linewidth=0.6, alpha=0.35, transform=pc)
        pts = tr["central"]
        ax.plot([p["lon"] for p in pts], [p["lat"] for p in pts], color=LEVEL_COLORS[agl], linewidth=2.0, transform=pc, label=f"Llegada a {agl} m s.n.s. ({pts[0]['p']:.0f} hPa)")
        sc = ax.scatter([p["lon"] for p in pts], [p["lat"] for p in pts], c=[p["q"] * 1000 for p in pts], cmap="BrBG", vmin=0, vmax=18, s=10, transform=pc, zorder=5)
        for p in pts:
            if p["hour"] in (-24, -48, -72):
                ax.annotate(f"{int(p['hour'])} h", (p["lon"], p["lat"]), xytext=(3, 3), textcoords="offset points", fontsize=7, color=LEVEL_COLORS[agl], transform=pc)
    mark_resistencia(ax, pc, 160)
    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.85)
    if sc is not None:
        cb = fig.colorbar(sc, ax=ax, orientation="horizontal", pad=0.06, fraction=0.04, aspect=40)
        cb.set_label("Humedad específica a lo largo de la trayectoria (g/kg)", fontsize=8)
    fig.suptitle(f"¿Por dónde pasó el aire húmedo antes de llegar a Resistencia?   ·   Trayectorias de masas de aire, retrógradas de {BACK_HOURS} h, llegada {t0:%d/%m/%Y %H} UTC (líneas finas: inicios desplazados ±0,5°)",
                 x=0.01, ha="left", fontsize=11, weight="bold")
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 1])
    for agl, tr in trajs.items():
        pts = tr["central"]
        hrs = [p["hour"] for p in pts]
        ax2.plot(hrs, [p["p"] for p in pts], color=LEVEL_COLORS[agl], linewidth=1.8, label=f"{agl} m")
        ax3.plot(hrs, [p["q"] * 1000 for p in pts], color=LEVEL_COLORS[agl], linewidth=1.8)
    ax2.invert_yaxis()
    ax2.set_ylabel("Presión (hPa)", fontsize=8.5)
    ax2.set_title("Presión de la parcela vs tiempo", fontsize=9.5, loc="left", weight="bold")
    ax2.legend(fontsize=7.5, frameon=False)
    ax3.set_ylabel("q (g/kg)", fontsize=8.5)
    ax3.set_xlabel("Horas antes de la llegada", fontsize=8.5)
    ax3.set_title("Humedad específica de la parcela vs tiempo", fontsize=9.5, loc="left", weight="bold")
    for a in (ax2, ax3):
        a.grid(True, color=GRID, linewidth=0.6)
        a.tick_params(labelsize=8)
        a.set_xlim(-BACK_HOURS, 0)
    fig.text(0.01, 0.005, "Trayectorias cinemáticas 3D (u, v, ω) con análisis GFS 0,5° cada 6 h, esquema de Petterssen, paso 15 min. Representan el movimiento estimado del aire; "
             "atravesar una región (p. ej., la Amazonia) no demuestra que la humedad se haya evaporado allí.", fontsize=7.4, color=MUTED, wrap=True)
    save_png(fig, path)


def section_chart(frame, azimuth, front_dist_km, path, title_note):
    lat, lon = frame["lat"], frame["lon"]
    dist = np.linspace(-600, 600, 61)
    az = math.radians(azimuth)
    plats = RES_LAT + np.degrees(dist * 1000 * math.cos(az) / R_EARTH)
    plons = RES_LON + np.degrees(dist * 1000 * math.sin(az) / (R_EARTH * np.cos(np.radians(RES_LAT))))
    interp = {}
    for key in ("t", "q", "r", "w", "u", "v"):
        f = RegularGridInterpolator((np.array(LEVELS[::-1], float), lat, lon), frame[key][::-1].astype("float64"), bounds_error=False, fill_value=np.nan)
        pts = np.array([[p, la, lo] for p in LEVELS for la, lo in zip(plats, plons)])
        interp[key] = f(pts).reshape(len(LEVELS), len(dist))
    p2 = np.array(LEVELS, float)[:, None] * np.ones_like(dist)[None, :]
    the = theta_e(interp["t"], interp["q"], p2)
    along = interp["u"] * math.sin(az) + interp["v"] * math.cos(az)
    fig, ax = plt.subplots(figsize=(11, 5.6))
    cf = ax.contourf(dist, LEVELS, interp["r"], levels=np.arange(10, 101, 10), cmap="BrBG", extend="both")
    cb = fig.colorbar(cf, ax=ax, pad=0.01)
    cb.set_label("Humedad relativa (%)", fontsize=8)
    cs = ax.contour(dist, LEVELS, the, levels=np.arange(290, 371, 4), colors="#7f1d1d", linewidths=0.9)
    ax.clabel(cs, fontsize=7, fmt="%d K")
    asc = ax.contour(dist, LEVELS, interp["w"], levels=[-1.0, -0.5, -0.2], colors="#1d4ed8", linewidths=[1.8, 1.3, 0.9], linestyles="solid")
    ax.clabel(asc, fontsize=6.5, fmt="%.1f")
    ws = ax.contour(dist, LEVELS, along, levels=np.arange(-30, 31, 5), colors="#374151", linewidths=0.5, linestyles="dashed")
    ax.clabel(ws, fontsize=6, fmt="%d")
    ax.axvline(0, color="#facc15", linewidth=2.0)
    ax.text(0, 505, " Resistencia", fontsize=8, va="top")
    if front_dist_km is not None:
        ax.axvline(front_dist_km, color="#1d4ed8", linewidth=1.5, linestyle=":")
        ax.text(front_dist_km, 980, " frente (algorítmico)", fontsize=7.5, color="#1d4ed8")
    ax.set_ylim(1000, 500)
    ax.set_yscale("log")
    ax.set_yticks(LEVELS[::2])
    ax.set_yticklabels([str(v) for v in LEVELS[::2]])
    ax.set_ylabel("Presión (hPa)")
    ax.set_xlabel(f"Distancia a Resistencia (km) a lo largo del azimut {azimuth:.0f}° (negativo: hacia {compass(-math.sin(az), -math.cos(az))}; positivo: hacia {compass(math.sin(az), math.cos(az))})", fontsize=8.5)
    ax.set_title(f"Estructura vertical de la atmósfera durante el ingreso del frente\nVálido {frame['valid']:%d/%m/%Y %H} UTC · GFS ciclo {frame['init']:%d/%m %H}Z · {title_note}", fontsize=10, loc="left")
    fig.text(0.01, -0.03, "Sombreado: humedad relativa. Contornos rojos: θe (K). Azul: ω < 0 (ascenso; Pa/s). Gris discontinuo: viento a lo largo del corte (m/s). "
             "Campos diagnósticos del modelo: no representan nubes ni precipitación observadas.", fontsize=7.4, color=MUTED)
    save_png(fig, path)
    return {"azimuth": azimuth, "maxAscentPaS": float(np.nanmin(interp["w"])), "valid": frame["valid"].isoformat()}


# =========================================================================== nucleo

def nearest_idx(frame):
    return int(np.argmin(abs(frame["lat"] - RES_LAT))), int(np.argmin(abs(frame["lon"] - RES_LON)))


def area_mean(arr, frame, radius_km=150):
    lat2, lon2 = np.meshgrid(frame["lat"], frame["lon"], indexing="ij")
    m = haversine(lat2, lon2, RES_LAT, RES_LON) <= radius_km
    return float(np.nanmean(arr[m]))


def front_near(fronts, max_km):
    best = None
    for fr in fronts:
        d = haversine(np.asarray(fr["lat"]), np.asarray(fr["lon"]), RES_LAT, RES_LON)
        i = int(np.argmin(d))
        if d[i] <= max_km and (best is None or d[i] < best[1]):
            best = (fr, float(d[i]), fr["lat"][i], fr["lon"][i])
    return best


def build(frames_an, frames_fc, init, t0, args) -> dict:
    field = WindField(frames_an)
    trajs = {}
    for agl in ARRIVAL_AGL:
        p0 = arrival_pressure(frames_an[-1], agl)
        central = integrate_back(field, t0.timestamp(), RES_LAT, RES_LON, p0, BACK_HOURS)
        offsets = [integrate_back(field, t0.timestamp(), RES_LAT + dy, RES_LON + dx, p0, BACK_HOURS) for dx, dy in ((0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5))]
        spread = {}
        for h in (24, 48, 72):
            c = [p for p in central if p["hour"] == -h]
            ds = [haversine(c[0]["lat"], c[0]["lon"], o[i]["lat"], o[i]["lon"]) for o in offsets for i in range(len(o)) if o[i]["hour"] == -h] if c else []
            spread[h] = float(np.mean(ds)) if ds else None
        trajs[agl] = {"central": central, "offsets": offsets, "arrivalPressure": p0, "spreadKm": spread}

    # regiones y aumentos de humedad
    traj_summary = {}
    for agl, tr in trajs.items():
        pts = tr["central"]
        at = {}
        for h in (24, 48, 72):
            m = [p for p in pts if p["hour"] == -h]
            if m:
                at[h] = {"region": region_name(m[0]["lat"], m[0]["lon"]), "lat": m[0]["lat"], "lon": m[0]["lon"], "p": m[0]["p"], "qGkg": m[0]["q"] * 1000}
        uptakes = []
        for i in range(0, len(pts) - 6, 6):
            newer, older = pts[i], pts[i + 6]  # pts[0] es la llegada; indices mayores son mas antiguos
            dq = (newer["q"] - older["q"]) * 1000
            if dq >= 0.5 and newer["p"] >= 700:
                mid = pts[i + 3]
                uptakes.append({"from": older["hour"], "to": newer["hour"], "dqGkg": dq, "region": region_name(mid["lat"], mid["lon"])})
        traj_summary[agl] = {"arrivalPressure": tr["arrivalPressure"], "arrivalQGkg": pts[0]["q"] * 1000, "positions": at,
                             "uptakes": uptakes, "spreadKm": tr["spreadKm"], "flag": pts[-1].get("flag"), "hoursComputed": -pts[-1]["hour"]}

    # cuadros de animacion: analisis ultimas 48 h + pronosticos
    an_frames = [f for f in frames_an if (t0 - f["valid"]).total_seconds() <= ANALYSIS_FRAMES_H * 3600]
    sequence = [("análisis", f) for f in an_frames] + [("pronóstico", f) for f in frames_fc]
    fronts_by_frame = []
    for kind, f in sequence:
        try:
            fronts_by_frame.append(detect_fronts(f))
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: detección frontal fallida {f['valid']:%Y%m%d%H}: {exc}")
            fronts_by_frame.append([])

    maps_dir = Path(args.maps_dir) if args.maps_dir else MAPS
    maps_dir.mkdir(parents=True, exist_ok=True)
    sa_ext, nea_ext = [-82, -30, -45, 8], [-67, -49, -35, -19]
    imgs_sa, imgs_nea, imgs_front = [], [], []
    for (kind, f), fr in zip(sequence, fronts_by_frame):
        imgs_sa.append(synoptic_frame(f, kind, init, fr, trajs, sa_ext, " · Sudamérica", t0))
        imgs_nea.append(synoptic_frame(f, kind, init, fr, trajs, nea_ext, " · NEA", t0))
        imgs_front.append(front_frame(f, kind, init, fr, [-75, -42, -42, -14]))
    save_gif(imgs_sa, maps_dir / "humedad_resistencia_sudamerica_latest.gif")
    save_gif(imgs_nea, maps_dir / "humedad_resistencia_nea_latest.gif")
    save_gif(imgs_front, maps_dir / "frente_frio_nea_latest.gif")
    trajectory_chart(trajs, t0, maps_dir / "trayectorias_resistencia_latest.png")

    # frente: cercania, direccion de avance y llegada
    front_events = []
    for (kind, f), fr in zip(sequence, fronts_by_frame):
        near = front_near([x for x in fr if x["type"] == "frío"], 1200)
        if near:
            front_events.append({"valid": f["valid"], "kind": kind, "distanceKm": near[1], "front": near[0]})
    arrival = next((e for e in front_events if e["distanceKm"] <= 150 and e["kind"] == "pronóstico"), None)
    if arrival is None:
        arrival = next((e for e in front_events if e["distanceKm"] <= 150), None)

    # corte vertical: perpendicular al frente frio mas cercano; si no hay, SO-NE
    sec_frame, azimuth, front_dist, note = frames_an[-1], 45.0, None, "sin frente frío detectado cerca: corte SO–NE por defecto"
    close = min(front_events, key=lambda e: e["distanceKm"]) if front_events else None
    if close and close["distanceKm"] <= 800:
        sec_frame = next(f for k, f in sequence if f["valid"] == close["valid"])
        nx, ny = close["front"]["normalX"], close["front"]["normalY"]
        azimuth = (math.degrees(math.atan2(nx, ny)) + 360) % 360  # hacia el lado calido
        near = front_near([close["front"]], 2000)
        d = near[1] if near else None
        dx = (near[3] - RES_LON) * math.cos(math.radians(RES_LAT)) if near else 0
        dy = (near[2] - RES_LAT) if near else 0
        front_dist = (d if (dx * math.sin(math.radians(azimuth)) + dy * math.cos(math.radians(azimuth))) > 0 else -d) if d is not None else None
        note = f"perpendicular al frente frío detectado ({close['distanceKm']:.0f} km)"
    section = section_chart(sec_frame, azimuth, front_dist, maps_dir / "corte_vertical_resistencia_latest.png", note)

    # diagnosticos puntuales en Resistencia
    f_now = frames_an[-1]
    i, j = nearest_idx(f_now)
    k850, k700, k500 = LEVELS.index(850), LEVELS.index(700), LEVELS.index(500)
    qu, qv = ivt(f_now)
    ivt_res = float(np.hypot(qu[i, j], qv[i, j]))
    ivt_dir = wind_from(qu[i, j], qv[i, j]) if ivt_res > 0 else "s/d"  # direccion desde la que llega el transporte
    u850, v850 = float(f_now["u"][k850, i, j]), float(f_now["v"][k850, i, j])
    mfc_now = area_mean(mfc850(f_now), f_now)
    w700_now = area_mean(f_now["w"][k700], f_now)
    the850 = theta_e(f_now["t"][k850, i, j], f_now["q"][k850, i, j], 850.0)
    the500 = theta_e(f_now["t"][k500, i, j], f_now["q"][k500, i, j], 500.0)
    lat, lon = f_now["lat"], f_now["lon"]
    box = (lat >= -25) & (lat <= -15)
    boxl = (lon >= -65) & (lon <= -55)
    vbox = f_now["v"][k850][np.ix_(box, boxl)]
    ubox = f_now["u"][k850][np.ix_(box, boxl)]
    spd_box = np.hypot(ubox, vbox)
    sallj = bool(np.nanmax(np.where(vbox < 0, spd_box, 0)) >= 12)
    fc_series = []
    for f in frames_fc:
        fi, fj = nearest_idx(f)
        fc_series.append({"valid": f["valid"].isoformat(), "precipMm": float(f["precip"][fi, fj]) if f.get("precip") is not None else None,
                          "precipRange": f.get("precipRange"), "mfc850": area_mean(mfc850(f), f), "w700": area_mean(f["w"][k700], f),
                          "t850": float(f["t"][k850, fi, fj] - 273.15)})
    precip_total = sum(x["precipMm"] for x in fc_series if x["precipMm"] is not None) if any(x["precipMm"] is not None for x in fc_series) else None
    max_conv = max((x["mfc850"] for x in fc_series), default=None)
    min_w = min((x["w700"] for x in fc_series), default=None)

    return {
        "trajs": traj_summary, "frontEvents": front_events, "arrival": arrival, "section": section,
        "point": {"ivt": ivt_res, "ivtFrom": ivt_dir, "u850": u850, "v850": v850, "wind850From": wind_from(u850, v850), "wind850Speed": float(math.hypot(u850, v850)),
                  "mfc850": mfc_now, "w700": w700_now, "dThetaE850_500": float(the850 - the500), "salljLike": sallj,
                  "salljMax": float(np.nanmax(spd_box))},
        "forecast": fc_series, "precipTotal48h": precip_total, "maxConv": max_conv, "minW700": min_w,
        "frames": [{"valid": f["valid"].isoformat(), "kind": k, "fronts": len(fr), "cold": sum(1 for x in fr if x["type"] == "frío")} for (k, f), fr in zip(sequence, fronts_by_frame)],
    }


def interpretation(res: dict, t0: datetime, init: datetime) -> dict:
    tr = res["trajs"]
    lines_regions = []
    for agl, s in tr.items():
        seq = [f"{h} h: {s['positions'][h]['region']} ({s['positions'][h]['p']:.0f} hPa, q {s['positions'][h]['qGkg']:.1f} g/kg)" for h in (24, 48, 72) if h in s["positions"]]
        lines_regions.append(f"Llegada a {agl} m s.n.s. (~{s['arrivalPressure']:.0f} hPa, q {s['arrivalQGkg']:.1f} g/kg): " + "; ".join(seq) + (f" [{s['flag']}]" if s.get("flag") else ""))
    uptake_txt = []
    for agl, s in tr.items():
        for u in s["uptakes"][:3]:
            uptake_txt.append(f"{agl} m: +{u['dqGkg']:.1f} g/kg entre {u['from']:.0f} y {u['to']:.0f} h sobre {u['region']}")
    p = res["point"]
    arrival = res["arrival"]
    ev = res["frontEvents"]
    if ev:
        e0 = min(ev, key=lambda e: e["distanceKm"])
        nx, ny = e0["front"]["normalX"], e0["front"]["normalY"]
        front_txt = (f"Sí: se detecta algorítmicamente un frente frío a {e0['distanceKm']:.0f} km de Resistencia ({e0['kind']} válido {e0['valid']:%d/%m %H} UTC), "
                     f"longitud {e0['front']['lengthKm']:.0f} km, gradiente máximo de θe {e0['front']['gradMax']:.1f} K/100 km.")
        dir_txt = f"El aire frío avanza hacia el {compass(nx, ny)} (desde el {compass(-nx, -ny)}), según la orientación del gradiente de θe y el viento normal al frente."
        arr_txt = (f"La zona frontal alcanzaría el área de Resistencia (≤ 150 km) hacia el {arrival['valid']:%d/%m %H} UTC ({arrival['kind']})." if arrival
                   else "La zona frontal no llega a 150 km de Resistencia dentro del horizonte analizado (hasta +48 h).")
    else:
        front_txt = "No se detecta un frente frío dentro de 1.200 km de Resistencia en el período analizado; no se fuerza una explicación frontal."
        dir_txt = "No aplica."
        arr_txt = "No aplica."
    conv_txt = (f"Convergencia media del flujo de humedad en 850 hPa (radio 150 km): {p['mfc850']:+.1f} g kg⁻¹ día⁻¹ en el análisis; "
                f"máximo pronosticado {res['maxConv']:+.1f} g kg⁻¹ día⁻¹." if res["maxConv"] is not None else f"Convergencia en 850 hPa: {p['mfc850']:+.1f} g kg⁻¹ día⁻¹.")
    asc_txt = (f"ω medio en 700 hPa: {p['w700']:+.2f} Pa/s en el análisis (negativo = ascenso); mínimo pronosticado {res['minW700']:+.2f} Pa/s. "
               f"θe(850) − θe(500) = {p['dThetaE850_500']:+.1f} K " + ("(inestabilidad potencial: el aire húmedo de capas bajas tiene más θe que la troposfera media)." if p["dThetaE850_500"] > 0 else "(sin inestabilidad potencial en esa capa)."))
    fc = res["forecast"]
    if res["precipTotal48h"] is not None:
        wet = [x for x in fc if x["precipMm"] is not None and x["precipMm"] >= 1]
        pr_txt = (f"GFS pronostica {res['precipTotal48h']:.1f} mm acumulados en las próximas 48 h (punto de grilla de 0,5° más cercano a Resistencia); "
                  + (f"intervalos con ≥ 1 mm: " + ", ".join(f"{datetime.fromisoformat(x['valid']):%d/%m %H} UTC ({x['precipMm']:.1f} mm)" for x in wet) if wet else "sin intervalos de 6 h con ≥ 1 mm."))
    else:
        pr_txt = "El campo de precipitación pronosticada no estuvo disponible en esta corrida."
    spreads = [s["spreadKm"].get(72) for s in tr.values() if s["spreadKm"].get(72)]
    unc = (f"Dispersión media de las trayectorias con inicio desplazado ±0,5°: {np.mean(spreads):.0f} km a −72 h. " if spreads else "") + \
          ("Modelo determinista único (GFS); campos cada 6 h a 0,5°; trayectorias cinemáticas sin turbulencia ni convección explícita; "
           "frentes por umbral objetivo, sensibles al suavizado; la precipitación del modelo puede diferir de la observada.")
    other = []
    if not ev:
        if p["mfc850"] > 10:
            other.append("convergencia de humedad en capas bajas")
        if p["dThetaE850_500"] > 0:
            other.append("inestabilidad potencial (convección)")
        if p["salljLike"]:
            other.append("chorro de capas bajas del norte (tipo SALLJ)")
    return {
        "observed": {
            "q1Regions": lines_regions,
            "q2Winds": (f"Viento en 850 hPa sobre Resistencia: del {p['wind850From']} a {p['wind850Speed'] * 3.6:.0f} km/h. "
                        f"Transporte integrado de vapor: {p['ivt']:.0f} kg m⁻¹ s⁻¹, llegando desde el {p['ivtFrom']}. "
                        + ("Viento del norte ≥ 12 m/s en 850 hPa sobre el norte de Paraguay/Bolivia oriental (criterio tipo SALLJ simplificado; máximo " + f"{p['salljMax']:.1f} m/s)." if p["salljLike"]
                           else f"Sin chorro de capas bajas del norte ≥ 12 m/s en la caja 15–25°S, 55–65°O (máximo {p['salljMax']:.1f} m/s).")),
            "q3Levels": "Las parcelas que llegan más húmedas son las de " + max(tr.items(), key=lambda kv: kv[1]["arrivalQGkg"])[0].__str__() + " m s.n.s.; el IVT se integra entre 1000 y 500 hPa.",
            "q7Convergence": conv_txt,
            "q8Ascent": asc_txt,
            "uptakes": uptake_txt or ["No se identifican aumentos de q ≥ 0,5 g/kg en 6 h por debajo de 700 hPa en las trayectorias centrales."],
        },
        "forecast": {"q4Front": front_txt, "q5Direction": dir_txt, "q6Arrival": arr_txt, "q9Precip": pr_txt},
        "physical": ("El aire húmedo que llega a Resistencia recorre las regiones indicadas; el transporte está dominado por el flujo de capas bajas. "
                     + ("La interacción con el aire más frío que avanza desde el sur puede forzar ascenso sobre la zona frontal. " if ev else "")
                     + ("Otros mecanismos presentes: " + ", ".join(other) + "." if other else "")),
        "uncertainty": unc,
        "notInferred": ("Las trayectorias no identifican dónde se evaporó el agua; los aumentos de q son un indicador de posible captación, no una atribución. "
                        "La convergencia y el ascenso son diagnósticos del modelo, no lluvia observada."),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", default=str(WORKDIR))
    parser.add_argument("--maps-dir", default=None)
    parser.add_argument("--output", default=str(OUT_JSON))
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    log: list[str] = []
    init = find_latest_cycle(workdir, args.timeout, args.offline, log)
    if init is None:
        print("ERROR: no hay un ciclo GFS completo disponible ni en caché. Se conservan los productos anteriores.")
        print("\n".join(log[-8:]))
        sys.exit(2)
    t0 = init
    analyses, missing = [], []
    for k in range(BACK_HOURS // 6, -1, -1):
        cyc = init - timedelta(hours=6 * k)
        path = get_file(workdir, cyc, 0, args.timeout, args.offline, log)
        if path is None:
            prev = cyc - timedelta(hours=6)
            path = get_file(workdir, prev, 6, args.timeout, args.offline, log)  # sustituto: pronostico +6 h del ciclo previo
            if path is None:
                missing.append(cyc)
                continue
            log.append(f"análisis {cyc:%Y%m%d%H} reemplazado por pronóstico +6 h de {prev:%Y%m%d%H}")
        analyses.append(read_frame(path, 0 if path.name.endswith("f000.grib2") else 6))
    # las trayectorias requieren continuidad: se usa el tramo continuo mas reciente
    cont = [analyses[-1]]
    for f in reversed(analyses[:-1]):
        if (cont[0]["valid"] - f["valid"]).total_seconds() == 6 * 3600:
            cont.insert(0, f)
        else:
            break
    if len(cont) < 5:
        print("ERROR: menos de 24 h continuas de análisis GFS; no se calculan trayectorias. Se conservan los productos anteriores.")
        sys.exit(2)
    forecasts = []
    for fh in FCST_HOURS:
        path = get_file(workdir, init, fh, args.timeout, args.offline, log)
        if path is not None:
            forecasts.append(read_frame(path, fh))
    hours_available = int((cont[-1]["valid"] - cont[0]["valid"]).total_seconds() // 3600)
    globals()["BACK_HOURS"] = min(BACK_HOURS, hours_available)
    res = build(cont, forecasts, init, t0, args)
    interp = interpretation(res, t0, init)
    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "module": "¿De dónde viene la humedad que puede producir lluvia en Resistencia?",
        "source": "NOAA GFS 0,5° (NOMADS filter_gfs_0p50.pl)",
        "init": init.isoformat(), "arrivalTime": t0.isoformat(),
        "analysisPeriod": {"from": cont[0]["valid"].isoformat(), "to": cont[-1]["valid"].isoformat()},
        "forecastPeriod": {"from": forecasts[0]["valid"].isoformat(), "to": forecasts[-1]["valid"].isoformat()} if forecasts else None,
        "missingAnalyses": [m.isoformat() for m in missing], "downloadLog": log[-30:],
        "status": "Actualizado" if not missing and len(forecasts) == len(FCST_HOURS) else "Parcial",
        "images": {"synopticSouthAmerica": "/public/maps/humedad_resistencia_sudamerica_latest.gif", "synopticNea": "/public/maps/humedad_resistencia_nea_latest.gif",
                   "trajectories": "/public/maps/trayectorias_resistencia_latest.png", "front": "/public/maps/frente_frio_nea_latest.gif",
                   "section": "/public/maps/corte_vertical_resistencia_latest.png"},
        "method": {
            "trajectories": f"Cinemáticas 3D (u, v, ω), esquema de Petterssen, paso 15 min, interpolación lineal en tiempo, log(p), lat y lon; {BACK_HOURS} h hacia atrás; llegada a {', '.join(str(a) for a in ARRIVAL_AGL)} m sobre el terreno del modelo; 4 inicios desplazados ±0,5° para dispersión.",
            "fronts": f"Parámetro frontal térmico (Hewson, 1998) sobre θe en 850 hPa suavizado (σ = {FRONT_SMOOTH_SIGMA} puntos), |∇θe| ≥ {FRONT_GRAD_MIN} K/100 km, longitud ≥ {FRONT_MIN_LENGTH_KM:.0f} km, excluyendo terreno > {FRONT_MAX_OROG_M:.0f} m; tipo según el viento normal (umbral {FRONT_ADVECTION_MS} m/s). Detección algorítmica, no análisis oficial.",
            "uptake": "Aumentos de humedad específica ≥ 0,5 g/kg en 6 h con la parcela por debajo de 700 hPa: indicador de posible captación, no atribución cuantitativa.",
            "ivt": "IVT = (1/g)∫qV dp entre 1000 y 500 hPa, excluyendo niveles bajo el terreno del modelo.",
            "precip": "APCP del GFS en intervalos de 6 h según el stepRange del GRIB (mm).",
        },
        "results": {k: v for k, v in res.items() if k not in ("frontEvents", "arrival")},
        "frontArrival": {"valid": res["arrival"]["valid"].isoformat(), "kind": res["arrival"]["kind"], "distanceKm": res["arrival"]["distanceKm"]} if res["arrival"] else None,
        "interpretation": interp,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, out)
    print(f"Modulo humedad Resistencia generado: {out}")
    print(f"Ciclo GFS {init:%Y-%m-%d %HZ}; análisis {len(cont)}; pronósticos {len(forecasts)}; frentes fríos cerca: {len(res['frontEvents'])}")


if __name__ == "__main__":
    main()
