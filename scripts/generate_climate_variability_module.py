#!/usr/bin/env python3
"""Modulo "Teleconexiones y Variabilidad Climatica - Argentina y NEA".

Indicadores: ENOS, IOD, MJO, SAM y SIS.
Incorporado en la auditoria del 2026-11-17 (segundo prompt multiagente).

Principios:
- Solo fuentes oficiales verificadas (NOAA/CPC y Australian Bureau of Meteorology).
- La fecha de observacion de cada indice se separa de la fecha de descarga.
- Si una fuente falla se conserva el ultimo archivo valido en cache y el indicador se marca "Historico".
- Un archivo descargado solo reemplaza al cache si supera la validacion del parser.
- No se combinan indices en puntajes ni se derivan milimetros o probabilidades de lluvia.
- SIS: metodologia identificada (Alvarez y Vera, CIMA), sin fuente operativa publica -> "Pendiente".
"""

from __future__ import annotations

import argparse
import html as html_lib
import json
import os
import re
import sys
import warnings
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKDIR = ROOT / "work" / "teleconexiones_modulo"
OUT_JSON = ROOT / "public" / "data" / "climate_variability_latest.json"
MAPS = ROOT / "public" / "maps"  # puede redefinirse con --maps-dir (pruebas)
USER_AGENT = "VP200-Argentina-climate-variability/1.0"


@dataclass(frozen=True)
class Source:
    key: str
    url: str
    cache_name: str
    binary: bool = False


SOURCES = {
    "enso_weekly": Source("enso_weekly", "https://www.cpc.ncep.noaa.gov/data/indices/wksst9120.for", "wksst9120.for"),
    "enso_roni": Source("enso_roni", "https://www.cpc.ncep.noaa.gov/data/indices/RONI.ascii.txt", "RONI.ascii.txt"),
    "enso_probs": Source("enso_probs", "https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/roni/probabilities/", "enso_probabilities.html"),
    "enso_disc": Source("enso_disc", "https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso_advisory/ensodisc.shtml", "ensodisc.html"),
    "enso_sst_map": Source("enso_sst_map", "https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso_advisory/figure01.gif", "cpc_figure01.gif", binary=True),
    "iod_weekly": Source("iod_weekly", "https://www.bom.gov.au/clim_data/IDCK000072/iod_1.txt", "bom_iod_1.txt"),
    "mjo_rmm": Source("mjo_rmm", "https://www.bom.gov.au/clim_data/IDCKGEM000/rmm.74toRealtime.txt", "bom_rmm.74toRealtime.txt"),
    "sam_daily": Source("sam_daily", "https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.aao.cdas.z700.19790101_current.csv", "cpc_aao_cdas_daily.csv"),
    "sam_gefs": Source("sam_gefs", "https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.aao.gefs.z700.120days.csv", "cpc_aao_gefs_120days.csv"),
}

# Antiguedad maxima de la fecha de observacion antes de marcar "Vencido" (dias).
MAX_AGE_DAYS = {
    "enso_weekly": 14,   # semana centrada; CPC actualiza semanalmente
    "enso_roni": 80,     # trimestre movil; fecha nominal = mes central
    "enso_probs": 45,    # se emite el 2.o jueves de cada mes
    "iod_weekly": 14,    # semana finalizada; BoM actualiza semanalmente
    "mjo_rmm": 7,        # diario
    "sam_daily": 7,      # diario
    "sis_cima": 12,      # diario; CIMA publica con algunos dias de demora
}

SIS_CIMA_PAGE = "http://climar.cima.fcen.uba.ar/Msis.php"
SIS_CIMA_SERIES = "http://climar.cima.fcen.uba.ar/GenerSerieAct.php?FechaI={start}&FechaF={end}"
SIS_WINDOW_DAYS = 150

MONTHS_EN = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
SEASONS = ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"]
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
MESES_ES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"]


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def iso(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, (date, pd.Timestamp)):
        return pd.Timestamp(value).date().isoformat()
    return str(value)


# --------------------------------------------------------------------------- descarga con cache

def download(source: Source, timeout: int) -> bytes:
    request = urllib.request.Request(source.url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read()
    if not data:
        raise ValueError("respuesta vacia")
    return data


def obtain(source: Source, workdir: Path, parser, timeout: int, offline: bool) -> tuple[object | None, dict]:
    """Descarga, valida con `parser` y solo entonces actualiza el cache. Si falla, usa el cache valido."""
    cache = workdir / source.cache_name
    info = {"url": source.url, "fromCache": False, "downloadedUtc": None, "cacheFile": str(cache.relative_to(ROOT)).replace("\\", "/") if cache.is_relative_to(ROOT) else str(cache), "error": None}
    if not offline:
        try:
            data = download(source, timeout)
            parsed = parser(data if source.binary else data.decode("utf-8", errors="replace"))
            tmp = cache.with_suffix(cache.suffix + ".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, cache)
            info["downloadedUtc"] = now_utc().isoformat()
            return parsed, info
        except Exception as exc:  # noqa: BLE001 - se registra y se recurre al cache
            info["error"] = f"{type(exc).__name__}: {exc}"
            print(f"WARNING: fuente {source.key} no disponible o invalida ({info['error']}). Se intenta cache.")
    if cache.exists():
        try:
            data = cache.read_bytes()
            parsed = parser(data if source.binary else data.decode("utf-8", errors="replace"))
            info["fromCache"] = True
            info["cacheModifiedUtc"] = datetime.fromtimestamp(cache.stat().st_mtime, timezone.utc).isoformat()
            return parsed, info
        except Exception as exc:  # noqa: BLE001
            info["error"] = (info["error"] or "") + f" | cache invalido: {exc}"
    return None, info


# --------------------------------------------------------------------------- parsers

def parse_wksst(text: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines():
        match = re.match(r"\s*(\d{2})([A-Z]{3})(\d{4})(.*)$", line)
        if not match:
            continue
        day, mon, year, rest = match.groups()
        nums = re.findall(r"-?\d+\.\d", rest)
        if len(nums) < 8 or mon not in MONTHS_EN:
            continue
        rows.append({"date": pd.Timestamp(int(year), MONTHS_EN[mon], int(day)), "nino34_sst": float(nums[4]), "nino34_ssta": float(nums[5])})
    if len(rows) < 52:
        raise ValueError("serie semanal Niño 3.4 incompleta")
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def season_center(season: str, year: int) -> pd.Timestamp:
    idx = SEASONS.index(season)  # DJF=0 -> mes central enero
    return pd.Timestamp(year, idx + 1, 15)


def parse_roni(text: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] in SEASONS and parts[1].isdigit():
            rows.append({"season": parts[0], "year": int(parts[1]), "date": season_center(parts[0], int(parts[1])), "roni": float(parts[2])})
    if len(rows) < 24:
        raise ValueError("serie RONI incompleta")
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def strip_tags(raw: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html_lib.unescape(text)).strip()


def parse_probs(raw: str) -> dict:
    rows = re.findall(r"<abbr>\s*([A-Z]{3})\s*<span.*?</abbr>\s*</th>\s*<td>(\d+)</td>\s*<td>(\d+)</td>\s*<td>(\d+)</td>", raw, re.S)
    if len(rows) < 3:
        raise ValueError("tabla de probabilidades CPC no encontrada")
    table = []
    for season, nina, neutral, nino in rows:
        total = int(nina) + int(neutral) + int(nino)
        if not 97 <= total <= 103:
            raise ValueError(f"probabilidades CPC inconsistentes en {season}: suma {total}")
        table.append({"season": season, "laNina": int(nina), "neutral": int(neutral), "elNino": int(nino)})
    issued = re.search(r"Issued\s+(" + "|".join(MONTH_NAMES) + r")\s+(\d{4})", strip_tags(raw))
    return {"table": table, "issued": f"{issued.group(1)} {issued.group(2)}" if issued else None,
            "issuedDate": pd.Timestamp(int(issued.group(2)), MONTH_NAMES.index(issued.group(1)) + 1, 1) if issued else None}


def parse_disc(raw: str) -> dict:
    text = strip_tags(raw)
    issued = re.search(r"(\d{1,2})\s+(" + "|".join(MONTH_NAMES) + r")\s+(\d{4})", text)
    alert = re.search(r"ENSO Alert System Status:\s*(.+?)\s*Synopsis:", text)
    synopsis = re.search(r"Synopsis:\s*(.+?\.)\s", text)
    following = re.search(r"next ENSO Diagnostics Discussion is scheduled for\s+(\d{1,2}\s+\w+\s+\d{4})", text)
    if not (issued and alert):
        raise ValueError("discusion diagnostica CPC sin fecha o estado de alerta")
    return {
        "issuedDate": pd.Timestamp(int(issued.group(3)), MONTH_NAMES.index(issued.group(2)) + 1, int(issued.group(1))),
        "alertStatus": alert.group(1).strip()[:120],
        "synopsis": synopsis.group(1).strip()[:400] if synopsis else None,
        "nextDiscussion": following.group(1) if following else None,
    }


def parse_gif(data: bytes) -> dict:
    if not (data[:6] in (b"GIF87a", b"GIF89a") and len(data) > 10_000):
        raise ValueError("imagen CPC invalida")
    return {"bytes": len(data)}


def parse_iod(text: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines():
        parts = line.strip().split(",")
        if len(parts) == 3 and parts[0].isdigit():
            rows.append({"start": pd.to_datetime(parts[0]), "date": pd.to_datetime(parts[1]), "dmi": float(parts[2])})
    if len(rows) < 52:
        raise ValueError("serie IOD semanal incompleta")
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def parse_rmm(text: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 7 or not parts[0].isdigit():
            continue
        try:
            year, month, day = int(parts[0]), int(parts[1]), int(parts[2])
            rmm1, rmm2, phase, amp = float(parts[3]), float(parts[4]), int(float(parts[5])), float(parts[6])
        except ValueError:
            continue
        if max(abs(rmm1), abs(rmm2), abs(amp)) > 900 or phase == 999:
            continue
        rows.append({"date": pd.Timestamp(year, month, day), "rmm1": rmm1, "rmm2": rmm2, "phase": phase, "amplitude": amp,
                     "method": parts[7] if len(parts) > 7 else None})
    if len(rows) < 60:
        raise ValueError("serie RMM incompleta")
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def parse_sam_daily(text: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines()[1:]:
        parts = line.strip().split(",")
        if len(parts) >= 4 and parts[0].isdigit():
            try:
                rows.append({"date": pd.Timestamp(int(parts[0]), int(parts[1]), int(parts[2])), "sam": float(parts[3])})
            except ValueError:
                continue
    if len(rows) < 365:
        raise ValueError("serie SAM diaria incompleta")
    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    return df[np.isfinite(df["sam"])]


def parse_sam_gefs(text: str) -> pd.DataFrame:
    lines = text.strip().splitlines()
    if not lines or not lines[0].lower().startswith("lead,member,time"):
        raise ValueError("encabezado GEFS AAO inesperado")
    from io import StringIO
    df = pd.read_csv(StringIO(text), parse_dates=["time", "valid_time"])
    df = df[np.isfinite(df["aao_index"])]
    if df.empty:
        raise ValueError("pronostico GEFS AAO vacio")
    latest = df["time"].max()
    sub = df[df["time"] == latest]
    if sub["member"].nunique() < 5:
        raise ValueError("pocos miembros GEFS en la ultima inicializacion")
    return sub.reset_index(drop=True)


def make_sis_parser(start: date):
    """Serie del indice SIS estandarizado publicada por CIMA (GenerSerieAct.php: var d0Act=[[dia, valor],...])."""
    def parse(text: str) -> pd.DataFrame:
        match = re.search(r"var\s+d0Act\s*=\s*(\[.*?\]\])", text, re.S)
        if not match:
            raise ValueError("serie SIS CIMA no encontrada")
        pairs = json.loads(re.sub(r"\s+", "", match.group(1)))
        rows = [{"date": pd.Timestamp(start) + pd.Timedelta(days=int(i)), "sis": float(v)} for i, v in pairs if v is not None]
        if len(rows) < 30:
            raise ValueError("serie SIS CIMA incompleta")
        return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    return parse


def sis_events(df: pd.DataFrame) -> list[dict]:
    """Eventos segun CIMA: |SIS| > 1; cortos < 5 dias, largos >= 5 dias."""
    events, current = [], None
    for _, row in df.iterrows():
        sign = 1 if row["sis"] > 1 else -1 if row["sis"] < -1 else 0
        if sign and current and current["sign"] == sign and (row["date"] - current["end"]).days == 1:
            current["end"] = row["date"]
            current["days"] += 1
        else:
            if current:
                events.append(current)
            current = {"sign": sign, "start": row["date"], "end": row["date"], "days": 1} if sign else None
    if current:
        events.append(current)
    for ev in events:
        ev["type"] = ("positivo" if ev["sign"] > 0 else "negativo") + (" largo" if ev["days"] >= 5 else " corto")
    return events


# --------------------------------------------------------------------------- utilidades de estado

def age_days(obs: pd.Timestamp | None, today: date) -> int | None:
    if obs is None:
        return None
    return (pd.Timestamp(today) - pd.Timestamp(obs).normalize()).days


def status_for(info: dict, obs: pd.Timestamp | None, key: str, today: date) -> tuple[str, str | None]:
    if obs is None:
        return "Error", info.get("error") or "Sin datos."
    age = age_days(obs, today)
    limit = MAX_AGE_DAYS.get(key)
    if limit is not None and age is not None and age > limit:
        return "Vencido", f"Último dato con {age} días (límite {limit})."
    if info.get("fromCache"):
        return "Histórico", f"Fuente no disponible en esta corrida; se usa el último archivo válido (descargado {info.get('cacheModifiedUtc', '')[:16]} UTC)."
    return "Actualizado", None


def worst(*states: str) -> str:
    order = ["Actualizado", "Histórico", "Vencido", "Error"]
    known = [s for s in states if s in order]
    return max(known, key=order.index) if known else "Error"


# --------------------------------------------------------------------------- graficos

STYLE = {"ink": "#132021", "muted": "#5d6e70", "grid": "#cddada", "accent": "#115e59",
         "warm": "#c2410c", "cool": "#1d4ed8", "neutral": "#94a3b8"}


def base_axes(ax, title: str, dates: bool = False):
    ax.set_title(title, loc="left", fontsize=11, weight="bold", color=STYLE["ink"])
    if dates:
        locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.grid(True, color=STYLE["grid"], linewidth=0.6, alpha=0.7)
    ax.tick_params(labelsize=8.5, colors=STYLE["muted"])
    for spine in ax.spines.values():
        spine.set_color(STYLE["grid"])


# Lluvia observada en Resistencia (panel inferior de IOD, MJO, SAM y SIS); se carga en main().
PRECIP: dict | None = None
PRECIP_NOTE = ("Lluvia: registro mensual SSAH (Resistencia). Rombos, meses sin registro y normal 1991–2020: estación SMN "
               "Resistencia Aero (OMM 87155), totales CLIMAT publicados por la JMA; si faltan, NOAA GHCN-Daily/GSOD.")


def precip_panel(ax_top, ax_bottom, start, end):
    """Dibuja la lluvia mensual bajo el grafico, con el mismo eje de fechas."""
    import precipitacion_resistencia as pr

    ax_top.set_xlim(pd.Timestamp(start), pd.Timestamp(end))
    pr.draw_panel(ax_bottom, PRECIP, start, end, STYLE)
    ax_top.tick_params(labelbottom=False)


def corner_note(ax, text: str):
    ax.text(0.02, 0.96, text, transform=ax.transAxes, va="top", ha="left", fontsize=9, color=STYLE["ink"],
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": STYLE["grid"], "alpha": 0.9})


def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # avisos cosmeticos del localizador de fechas
        fig.savefig(tmp, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    os.replace(tmp, path)


def mark_nino34(path: Path) -> bool:
    """Dibuja el recuadro de la region Nino 3.4 (5N-5S, 170W-120W) sobre la figura oficial de la CPC.

    La figura no trae georreferencia: se calibra con el marco del mapa (120E a 70W, 30N a 30S), la linea
    de 180 y el ecuador que dibuja la propia CPC. Si la calibracion no cierra (cambio de formato de la
    figura), no se dibuja nada y se deja la figura original.
    """
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    im = Image.open(path)
    rgb = im.convert("RGB")
    a = np.asarray(rgb).astype(int)
    dark = a.sum(axis=2) < 150
    H, W = dark.shape
    rows = np.where(dark.sum(axis=1) > W * 0.5)[0]
    cols = np.where(dark.sum(axis=0) > H * 0.35)[0]

    def groups(idx):
        out, cur = [], []
        for v in idx:
            if cur and v - cur[-1] > 3:
                out.append(sum(cur) / len(cur)); cur = []
            cur.append(int(v))
        if cur:
            out.append(sum(cur) / len(cur))
        return out

    xs, ys = groups(cols), groups(rows)
    if len(xs) < 3 or len(ys) < 3:
        print("Nino 3.4: no se reconocio el marco de la figura CPC; se publica sin recuadro.")
        return False
    left, right = xs[0], xs[-1]
    x180 = min(xs[1:-1], key=lambda x: abs((x - left) / (right - left) - 60 / 170))
    ppd = (x180 - left) / 60.0                      # pixeles por grado de longitud
    # bajo el mapa hay lineas de la barra de colores: los bordes se eligen con la escala de longitud
    top = ys[0]
    yeq = min(ys, key=lambda y: abs(y - (top + 30 * ppd)))
    bottom = min(ys, key=lambda y: abs(y - (top + 60 * ppd)))
    ok = (abs(left + 170 * ppd - right) < 0.02 * (right - left)           # borde derecho en 70W
          and abs((yeq - top) / ppd - 30) < 1.5 and abs((bottom - yeq) / ppd - 30) < 1.5)  # 30N / 30S
    if not ok:
        print("Nino 3.4: la calibracion de la figura CPC no cierra; se publica sin recuadro.")
        return False

    def lonx(lon_e: float) -> float:
        return left + (lon_e - 120.0) * ppd

    def laty(lat: float) -> float:
        return yeq - lat * ppd

    x0, x1, y0, y1 = lonx(190), lonx(240), laty(5), laty(-5)   # 170W = 190E, 120W = 240E
    d = ImageDraw.Draw(rgb)
    lw = max(3, round(ppd * 0.45))
    d.rectangle((x0, y0, x1, y1), outline=(0, 0, 0), width=lw)
    d.rectangle((x0 + lw, y0 + lw, x1 - lw, y1 - lw), outline=(255, 255, 255), width=max(1, lw // 2))
    try:
        from matplotlib import font_manager
        font = ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), max(14, round(ppd * 3.2)))
    except Exception:
        font = ImageFont.load_default()
    label = "Niño 3.4"
    tb = d.textbbox((0, 0), label, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    pad = max(4, round(ppd * 0.6))
    bx0 = (x0 + x1) / 2 - tw / 2 - pad
    by1 = y0 - lw - round(ppd * 0.8)
    by0 = by1 - th - 2 * pad
    d.rounded_rectangle((bx0, by0, bx0 + tw + 2 * pad, by1), radius=pad, fill=(255, 255, 255), outline=(0, 0, 0), width=2)
    d.text((bx0 + pad - tb[0], by0 + pad - tb[1]), label, fill=(0, 0, 0), font=font)
    tmp = path.with_name(path.stem + ".n34.gif")
    rgb.convert("P", palette=Image.ADAPTIVE, colors=256).save(tmp, format="GIF")
    os.replace(tmp, path)
    return True


def plot_enso(weekly: pd.DataFrame | None, roni: pd.DataFrame | None, probs: dict | None, path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1.25, 1.1, 1.0], "wspace": 0.28})
    ax = axes[0]
    if weekly is not None:
        w = weekly[weekly["date"] >= weekly["date"].max() - pd.Timedelta(days=3 * 365)]
        ax.plot(w["date"], w["nino34_ssta"], color=STYLE["ink"], linewidth=1.4)
        ax.fill_between(w["date"], 0, w["nino34_ssta"], where=w["nino34_ssta"] >= 0, color=STYLE["warm"], alpha=0.25, linewidth=0)
        ax.fill_between(w["date"], 0, w["nino34_ssta"], where=w["nino34_ssta"] < 0, color=STYLE["cool"], alpha=0.25, linewidth=0)
        last = w.iloc[-1]
        corner_note(ax, f"Última semana ({last['date']:%d/%m/%Y}): {last['nino34_ssta']:+.1f} °C")
    for y in (0.5, -0.5):
        ax.axhline(y, color=STYLE["muted"], linestyle="--", linewidth=0.8)
    ax.axhline(0, color=STYLE["ink"], linewidth=0.6)
    base_axes(ax, "Niño 3.4 semanal (OISST, °C)", dates=True)

    ax = axes[1]
    if roni is not None:
        r = roni[roni["date"] >= roni["date"].max() - pd.DateOffset(years=8)]
        colors = [STYLE["warm"] if v >= 0.5 else STYLE["cool"] if v <= -0.5 else STYLE["neutral"] for v in r["roni"]]
        ax.bar(r["date"], r["roni"], width=25, color=colors)
        last = r.iloc[-1]
        corner_note(ax, f"Último: {last['season']} {last['year']} = {last['roni']:+.2f}")
    for y in (0.5, -0.5):
        ax.axhline(y, color=STYLE["muted"], linestyle="--", linewidth=0.8)
    base_axes(ax, "RONI trimestral (CPC, umbral ±0,5)", dates=True)

    ax = axes[2]
    if probs:
        seasons = [row["season"] for row in probs["table"]]
        x = np.arange(len(seasons))
        width = 0.27
        ax.bar(x - width, [row["laNina"] for row in probs["table"]], width, color=STYLE["cool"], label="La Niña")
        ax.bar(x, [row["neutral"] for row in probs["table"]], width, color=STYLE["neutral"], label="Neutral")
        ax.bar(x + width, [row["elNino"] for row in probs["table"]], width, color=STYLE["warm"], label="El Niño")
        ax.set_xticks(x, seasons, fontsize=8)
        ax.set_ylim(0, 105)
        ax.set_ylabel("%", fontsize=8.5, color=STYLE["muted"])
        ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    else:
        ax.text(0.5, 0.5, "Probabilidades oficiales no disponibles", ha="center", va="center", transform=ax.transAxes, color=STYLE["muted"])
    base_axes(ax, f"Probabilidades CPC · {issued_es(probs)}")
    fig.text(0.01, -0.02, "Fuentes: NOAA/CPC — Niño 3.4 semanal OISST v2.1 (wksst9120.for, base 1991–2020), RONI trimestral ERSSTv6 y tabla oficial de probabilidades ENSO. Gráfico generado localmente con los valores publicados.", fontsize=8, color=STYLE["muted"])
    save(fig, path)


def plot_iod(iod: pd.DataFrame | None, path: Path):
    fig, (ax, axp) = plt.subplots(2, 1, figsize=(11, 5.9), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.5], "hspace": 0.32})
    w = None
    if iod is not None:
        w = iod[iod["date"] >= iod["date"].max() - pd.Timedelta(days=3 * 365)]
        ax.plot(w["date"], w["dmi"], color=STYLE["ink"], linewidth=1.4)
        ax.fill_between(w["date"], 0.4, w["dmi"], where=w["dmi"] >= 0.4, color=STYLE["warm"], alpha=0.3, linewidth=0)
        ax.fill_between(w["date"], -0.4, w["dmi"], where=w["dmi"] <= -0.4, color=STYLE["cool"], alpha=0.3, linewidth=0)
        last = w.iloc[-1]
        corner_note(ax, f"Semana al {last['date']:%d/%m/%Y}: {last['dmi']:+.2f} °C")
    for y in (0.4, -0.4):
        ax.axhline(y, color=STYLE["muted"], linestyle="--", linewidth=0.8)
    ax.axhline(0, color=STYLE["ink"], linewidth=0.6)
    base_axes(ax, "IOD · Dipole Mode Index semanal (°C) · umbrales BoM ±0,4 °C", dates=True)
    if w is not None and not w.empty:
        precip_panel(ax, axp, w["date"].min() - pd.Timedelta(days=7), w["date"].max() + pd.Timedelta(days=21))
    fig.text(0.01, -0.02, "Fuente: Australian Bureau of Meteorology, índice IOD semanal (iod_1.txt). Las bandas marcan valores sobre los umbrales; un evento requiere valores sostenidos.\n" + PRECIP_NOTE, fontsize=8, color=STYLE["muted"])
    save(fig, path)


def plot_mjo(rmm: pd.DataFrame | None, path: Path):
    fig = plt.figure(figsize=(13, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.25], height_ratios=[3, 1.5], hspace=0.32, wspace=0.18)
    ax = fig.add_subplot(gs[:, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    axp = fig.add_subplot(gs[1, 1], sharex=ax2)
    lim = 4
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=STYLE["muted"], linewidth=1))
    for angle in range(0, 360, 45):
        rad = np.deg2rad(angle)
        ax.plot([np.cos(rad), lim * 1.5 * np.cos(rad)], [np.sin(rad), lim * 1.5 * np.sin(rad)], color=STYLE["grid"], linewidth=0.8)
    ax.plot([-lim, -1], [0, 0], color=STYLE["grid"], linewidth=0.8)
    # numeracion estandar de fases Wheeler-Hendon (2004)
    for phase, (x, y) in {1: (-3.3, -1.4), 2: (-1.4, -3.3), 3: (1.4, -3.3), 4: (3.3, -1.4), 5: (3.3, 1.4), 6: (1.4, 3.3), 7: (-1.4, 3.3), 8: (-3.3, 1.4)}.items():
        ax.text(x, y, str(phase), ha="center", va="center", fontsize=12, color=STYLE["muted"], weight="bold")
    ax.text(0, -3.85, "Océano Índico", ha="center", fontsize=8, color=STYLE["muted"])
    ax.text(3.85, 0, "Continente Marítimo", rotation=-90, va="center", fontsize=8, color=STYLE["muted"])
    ax.text(0, 3.85, "Pacífico Occidental", ha="center", va="top", fontsize=8, color=STYLE["muted"])
    ax.text(-3.85, 0, "Hemisferio Occ. y África", rotation=90, va="center", fontsize=8, color=STYLE["muted"])
    if rmm is not None:
        r = rmm.tail(40)
        ax.plot(r["rmm1"], r["rmm2"], color=STYLE["accent"], linewidth=1.6)
        ax.scatter(r["rmm1"], r["rmm2"], c=np.linspace(0.25, 1, len(r)), cmap="Greens", s=14, zorder=3)
        ax.scatter([r["rmm1"].iloc[0]], [r["rmm2"].iloc[0]], marker="s", color=STYLE["muted"], s=30, zorder=4)
        ax.scatter([r["rmm1"].iloc[-1]], [r["rmm2"].iloc[-1]], marker="o", color=STYLE["ink"], s=50, zorder=5)
        ax.annotate(f"{r['date'].iloc[-1]:%d/%m}", (r["rmm1"].iloc[-1], r["rmm2"].iloc[-1]), xytext=(6, 6), textcoords="offset points", fontsize=8.5)
        ax.annotate(f"{r['date'].iloc[0]:%d/%m}", (r["rmm1"].iloc[0], r["rmm2"].iloc[0]), xytext=(6, -10), textcoords="offset points", fontsize=8, color=STYLE["muted"])
    ax.set_xlabel("RMM1", fontsize=8.5)
    ax.set_ylabel("RMM2", fontsize=8.5)
    base_axes(ax, "Diagrama de fases RMM · últimos 40 días (observado)")

    if rmm is not None:
        r = rmm.tail(120)
        ax2.plot(r["date"], r["amplitude"], color=STYLE["ink"], linewidth=1.4)
        ax2.fill_between(r["date"], 1, r["amplitude"], where=r["amplitude"] >= 1, color=STYLE["accent"], alpha=0.25, linewidth=0)
    ax2.axhline(1, color=STYLE["muted"], linestyle="--", linewidth=0.8)
    ax2.set_ylim(bottom=0)
    base_axes(ax2, "Amplitud RMM · últimos 120 días (≥ 1: MJO activa)", dates=True)
    if rmm is not None:
        r = rmm.tail(120)
        precip_panel(ax2, axp, r["date"].min() - pd.Timedelta(days=2), r["date"].max() + pd.Timedelta(days=4))
    fig.text(0.01, -0.02, "Fuente: Australian Bureau of Meteorology, índice RMM (Wheeler y Hendon, 2004). Pronóstico de trayectoria: no publicado en formato procesable.\n" + PRECIP_NOTE, fontsize=8, color=STYLE["muted"])
    save(fig, path)


def plot_sam(sam: pd.DataFrame | None, gefs: pd.DataFrame | None, path: Path):
    fig, (ax, axp) = plt.subplots(2, 1, figsize=(11, 6.1), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.5], "hspace": 0.32})
    t0 = t1 = None
    if sam is not None:
        s = sam[sam["date"] >= sam["date"].max() - pd.Timedelta(days=150)].copy()
        t0, t1 = s["date"].min(), s["date"].max()
        s["mean7"] = s["sam"].rolling(7, min_periods=5).mean()
        ax.plot(s["date"], s["sam"], color=STYLE["neutral"], linewidth=0.9, label="Diario (CDAS)")
        ax.plot(s["date"], s["mean7"], color=STYLE["ink"], linewidth=1.8, label="Media 7 días")
    if gefs is not None:
        g = gefs.groupby("valid_time")["aao_index"]
        stats = pd.DataFrame({"median": g.median(), "p10": g.quantile(0.1), "p90": g.quantile(0.9)}).reset_index()
        ax.fill_between(stats["valid_time"], stats["p10"], stats["p90"], color=STYLE["accent"], alpha=0.2, linewidth=0, label="GEFS percentil 10–90")
        ax.plot(stats["valid_time"], stats["median"], color=STYLE["accent"], linewidth=1.8, linestyle="--", label="GEFS mediana")
        t1 = max(t1, stats["valid_time"].max()) if t1 is not None else stats["valid_time"].max()
    for y in (1, -1):
        ax.axhline(y, color=STYLE["muted"], linestyle="--", linewidth=0.8)
    ax.axhline(0, color=STYLE["ink"], linewidth=0.6)
    ax.legend(fontsize=7.5, frameon=False, ncol=4, loc="upper left")
    base_axes(ax, "SAM/AAO diario (CPC) y pronóstico por conjunto GEFS · umbrales ±1", dates=True)
    if t0 is not None:
        precip_panel(ax, axp, pd.Timestamp(t0) - pd.Timedelta(days=3), pd.Timestamp(t1) + pd.Timedelta(days=4))
    fig.text(0.01, -0.02, "Fuente: NOAA/CPC, índice AAO diario CDAS (700 hPa) y pronóstico GEFS de 31 miembros. Las bandas del conjunto no están calibradas.\n" + PRECIP_NOTE, fontsize=8, color=STYLE["muted"])
    save(fig, path)


def plot_sis(sis: pd.DataFrame | None, path: Path):
    fig, (ax, axp) = plt.subplots(2, 1, figsize=(11, 5.9), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.5], "hspace": 0.32})
    if sis is not None:
        ax.plot(sis["date"], sis["sis"], color=STYLE["ink"], linewidth=1.5)
        ax.fill_between(sis["date"], 1, sis["sis"], where=sis["sis"] > 1, color=STYLE["accent"], alpha=0.3, linewidth=0, label="Fase positiva intensa")
        ax.fill_between(sis["date"], -1, sis["sis"], where=sis["sis"] < -1, color=STYLE["warm"], alpha=0.3, linewidth=0, label="Fase negativa intensa")
        prelim = sis[sis["date"] > sis["date"].max() - pd.Timedelta(days=10)]
        ax.axvspan(prelim["date"].min(), prelim["date"].max(), color=STYLE["grid"], alpha=0.4, linewidth=0, label="Últimos 10 días (pueden cambiar)")
        last = sis.iloc[-1]
        corner_note(ax, f"Último dato ({last['date']:%d/%m/%Y}): {last['sis']:+.2f}")
        ax.legend(fontsize=7.5, frameon=False, loc="lower left", ncol=3)
    for y in (1, -1):
        ax.axhline(y, color=STYLE["muted"], linestyle="--", linewidth=0.8)
    ax.axhline(0, color=STYLE["ink"], linewidth=0.6)
    base_axes(ax, "SIS · índice estandarizado (CIMA) · eventos |SIS| > 1", dates=True)
    if sis is not None and not sis.empty:
        precip_panel(ax, axp, sis["date"].min() - pd.Timedelta(days=3), sis["date"].max() + pd.Timedelta(days=4))
    fig.text(0.01, -0.02, "Fuente: CIMA (UBA-CONICET), Portal CLIMAR, índice SIS calculado con datos NOAA/CPC según Alvarez y otros (2014). Sin pronóstico publicado.\n" + PRECIP_NOTE, fontsize=8, color=STYLE["muted"])
    save(fig, path)


# --------------------------------------------------------------------------- clasificaciones e interpretaciones

def issued_es(probs: dict | None) -> str:
    if not probs or probs.get("issuedDate") is None:
        return "s/d"
    issued = probs["issuedDate"]
    return f"{MESES_ES[issued.month - 1]} de {issued.year}"


def enso_phase(value: float | None) -> str:
    if value is None:
        return "Sin dato"
    return "El Niño" if value >= 0.5 else "La Niña" if value <= -0.5 else "Neutral"


def consecutive(values: list[float], test) -> int:
    count = 0
    for v in reversed(values):
        if test(v):
            count += 1
        else:
            break
    return count


MJO_REGION = {1: "Hemisferio Occidental y África", 2: "Océano Índico", 3: "Océano Índico", 4: "Continente Marítimo",
              5: "Continente Marítimo", 6: "Pacífico Occidental", 7: "Pacífico Occidental", 8: "Hemisferio Occidental y África"}


def season_of(month: int) -> str:
    return {12: "DEF", 1: "DEF", 2: "DEF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}[month]


def build(args) -> dict:
    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    today = now_utc().date()
    got = {}
    for key, parser in [("enso_weekly", parse_wksst), ("enso_roni", parse_roni), ("enso_probs", parse_probs), ("enso_disc", parse_disc),
                        ("enso_sst_map", parse_gif), ("iod_weekly", parse_iod), ("mjo_rmm", parse_rmm),
                        ("sam_daily", parse_sam_daily), ("sam_gefs", parse_sam_gefs)]:
        got[key] = obtain(SOURCES[key], workdir, parser, args.timeout, args.offline)
        status = "cache" if got[key][1]["fromCache"] else ("ok" if got[key][0] is not None else "ERROR")
        print(f"Fuente {key}: {status}")

    sis_start = today - timedelta(days=SIS_WINDOW_DAYS)
    sis_end = today + timedelta(days=15)
    sis_src = Source("sis_cima", SIS_CIMA_SERIES.format(start=sis_start.isoformat(), end=sis_end.isoformat()), "cima_sis_serie.js")
    got["sis_cima"] = obtain(sis_src, workdir, make_sis_parser(sis_start), args.timeout, args.offline)
    meta_file = workdir / "cima_sis_serie.start"
    cache = workdir / "cima_sis_serie.js"
    if got["sis_cima"][0] is not None and not got["sis_cima"][1].get("fromCache"):
        meta_file.write_text(sis_start.isoformat())
    elif cache.exists() and meta_file.exists():
        # El cache corresponde a la ventana de la corrida en que se descargo: se reinterpreta con su fecha de inicio.
        try:
            old_start = date.fromisoformat(meta_file.read_text().strip())
            got["sis_cima"] = (make_sis_parser(old_start)(cache.read_text(encoding="utf-8", errors="replace")),
                               {**got["sis_cima"][1], "fromCache": True,
                                "cacheModifiedUtc": datetime.fromtimestamp(cache.stat().st_mtime, timezone.utc).isoformat()})
        except Exception as exc:  # noqa: BLE001
            got["sis_cima"] = (None, {**got["sis_cima"][1], "error": f"cache SIS invalido: {exc}"})
    elif got["sis_cima"][1].get("fromCache"):
        got["sis_cima"] = (None, {**got["sis_cima"][1], "error": "cache SIS sin fecha de inicio registrada"})
    print(f"Fuente sis_cima: {'cache' if got['sis_cima'][1].get('fromCache') else ('ok' if got['sis_cima'][0] is not None else 'ERROR')}")

    weekly, w_info = got["enso_weekly"]
    roni, r_info = got["enso_roni"]
    probs, p_info = got["enso_probs"]
    disc, d_info = got["enso_disc"]
    sstmap, m_info = got["enso_sst_map"]
    iod, i_info = got["iod_weekly"]
    rmm, j_info = got["mjo_rmm"]
    sam, s_info = got["sam_daily"]
    gefs, g_info = got["sam_gefs"]

    # imagen oficial CPC: copia atomica al directorio publico solo si es valida
    sst_map_public = None
    if sstmap is not None:
        src = workdir / SOURCES["enso_sst_map"].cache_name
        dst = MAPS / "cv_enso_sst_cpc_latest.gif"
        tmp = dst.with_name(dst.stem + ".tmp.gif")
        tmp.write_bytes(src.read_bytes())
        try:
            mark_nino34(tmp)   # recuadro de la region Nino 3.4 sobre la figura oficial
        except Exception as exc:
            print(f"Nino 3.4: no se pudo marcar la region ({exc}); se publica la figura original.")
            tmp.write_bytes(src.read_bytes())
        os.replace(tmp, dst)
        sst_map_public = "/public/maps/cv_enso_sst_cpc_latest.gif"

    global PRECIP
    try:
        import precipitacion_resistencia as pr
        PRECIP = pr.build(workdir)
        pr.write_json(PRECIP, MAPS.parent / "data" / "precipitacion_resistencia.json")
        for c in PRECIP["comparison"]:
            print("Lluvia {anio}-{mes:02d}: SSAH {ssah_mm} mm | SMN CLIMAT {j} | GHCN {g} | GSOD {s}".format(
                j=f"{c['smn_climat_mm']} mm" if "smn_climat_mm" in c else "s/d",
                g=f"{c['ghcn_mm']} mm ({c['ghcn_dias']} d)" if "ghcn_mm" in c else "s/d",
                s=f"{c['gsod_mm']} mm ({c['gsod_dias']} d)" if "gsod_mm" in c else "s/d", **c))
    except Exception as exc:
        print(f"Lluvia observada no disponible: {exc}")
        PRECIP = None
    plot_enso(weekly, roni, probs, MAPS / "cv_enso_latest.png")
    plot_iod(iod, MAPS / "cv_iod_latest.png")
    plot_mjo(rmm, MAPS / "cv_mjo_latest.png")
    plot_sam(sam, gefs, MAPS / "cv_sam_latest.png")
    sis, sis_info = got["sis_cima"]
    plot_sis(sis, MAPS / "cv_sis_latest.png")

    month = today.month
    season = season_of(month)
    indicators = {}

    # ---------------- ENOS
    w_last = weekly.iloc[-1] if weekly is not None else None
    r_last = roni.iloc[-1] if roni is not None else None
    st_w, msg_w = status_for(w_info, w_last["date"] if w_last is not None else None, "enso_weekly", today)
    st_r, msg_r = status_for(r_info, r_last["date"] if r_last is not None else None, "enso_roni", today)
    st_p, msg_p = status_for(p_info, probs["issuedDate"] if probs else None, "enso_probs", today)
    phase = enso_phase(float(r_last["roni"]) if r_last is not None else None)
    if probs:
        first = probs["table"][0]
        persistence = [row for row in probs["table"] if row["elNino"] >= 50] if phase == "El Niño" else [row for row in probs["table"] if row["laNina"] >= 50] if phase == "La Niña" else []
        outlook = (f"Probabilidades oficiales CPC ({issued_es(probs)}): {first['season']} El Niño {first['elNino']} %, Neutral {first['neutral']} %, La Niña {first['laNina']} %; "
                   f"{probs['table'][-1]['season']} El Niño {probs['table'][-1]['elNino']} %, Neutral {probs['table'][-1]['neutral']} %, La Niña {probs['table'][-1]['laNina']} %.")
        if persistence and phase in ("El Niño", "La Niña"):
            outlook += f" La fase actual mantiene ≥ 50 % hasta {persistence[-1]['season']}."
    else:
        outlook = "Probabilidades oficiales no disponibles en esta corrida."
    enso_impact_assoc = ("Durante El Niño, en primavera y verano aumenta la frecuencia e intensidad de las lluvias en el centro-este y norte argentino, "
                         "con señal más marcada en Misiones, Corrientes, norte de Santa Fe y el Litoral (SMN; Grimm et al., 2000). "
                         "La Niña tiende a la señal opuesta. El oeste del NOA y parte de Cuyo/Patagonia responden de forma distinta según la estación.")
    indicators["enso"] = {
        "key": "enso", "name": "ENOS", "fullName": "El Niño–Oscilación del Sur",
        "value": float(r_last["roni"]) if r_last is not None else None, "valueLabel": f"RONI {r_last['season']} {r_last['year']}" if r_last is not None else None, "unit": "°C",
        "weeklyValue": float(w_last["nino34_ssta"]) if w_last is not None else None, "weeklyDate": iso(w_last["date"]) if w_last is not None else None,
        "phase": phase, "phaseCriterion": "RONI ≥ +0,5 El Niño; ≤ −0,5 La Niña (umbral CPC)",
        "officialAlert": disc["alertStatus"] if disc else None, "officialSynopsis": disc["synopsis"] if disc else None,
        "officialIssued": iso(disc["issuedDate"]) if disc else None, "nextOfficialUpdate": disc["nextDiscussion"] if disc else None,
        "observationDate": iso(r_last["date"]) if r_last is not None else None, "observationLabel": f"trimestre {r_last['season']} {r_last['year']}" if r_last is not None else None,
        "outlook": outlook, "forecastHorizon": f"{probs['table'][0]['season']}–{probs['table'][-1]['season']} (9 trimestres)" if probs else None,
        "probabilities": probs["table"] if probs else None, "probabilitiesIssued": issued_es(probs) if probs else None,
        "uncertainty": "Probabilidades oficiales por categoría (CPC); no se calibran ni recombinan localmente.",
        "status": worst(st_w, st_r, st_p), "statusDetail": "; ".join(m for m in (msg_w, msg_r, msg_p) if m) or None,
        "baseline": "1991–2020", "sources": [SOURCES["enso_weekly"].url, SOURCES["enso_roni"].url, SOURCES["enso_probs"].url, SOURCES["enso_disc"].url],
        "images": {"chart": "/public/maps/cv_enso_latest.png", "sstMap": sst_map_public},
        "interpretation": {
            "represents": "Acoplamiento océano-atmósfera del Pacífico ecuatorial. El RONI resta la anomalía media tropical a Niño 3.4 y es el índice oficial de monitoreo de la CPC.",
            "current": f"{phase}" + (f"; RONI {r_last['season']} {r_last['year']} {r_last['roni']:+.2f}" if r_last is not None else "") + (f"; Niño 3.4 semanal {w_last['nino34_ssta']:+.1f} °C (semana centrada {w_last['date']:%d/%m/%Y})" if w_last is not None else "") + (f". Estado oficial CPC: {disc['alertStatus']}." if disc else "."),
            "outlook": outlook,
            "association": enso_impact_assoc,
            "uncertainty": "La señal regional de lluvia depende de la estación y de otros forzantes (IOD, SAM, Atlántico Sur); aun con El Niño intenso, los impactos no están garantizados.",
            "doNotInfer": "No implica milímetros ni fechas de eventos; no reemplaza los pronósticos estacionales del SMN ni los pronósticos meteorológicos de corto plazo.",
        },
    }

    # ---------------- IOD
    i_last = iod.iloc[-1] if iod is not None else None
    st_i, msg_i = status_for(i_info, i_last["date"] if i_last is not None else None, "iod_weekly", today)
    if iod is not None:
        vals = iod["dmi"].tolist()
        above = consecutive(vals, lambda v: v >= 0.4)
        below = consecutive(vals, lambda v: v <= -0.4)
        latest = float(i_last["dmi"])
        if latest >= 0.4:
            iod_phase = "Positiva (sobre umbral)"
            iod_detail = f"{above} semana(s) consecutiva(s) ≥ +0,4 °C"
        elif latest <= -0.4:
            iod_phase = "Negativa (bajo umbral)"
            iod_detail = f"{below} semana(s) consecutiva(s) ≤ −0,4 °C"
        else:
            iod_phase = "Neutral"
            iod_detail = "dentro de ±0,4 °C"
        trend = latest - float(iod["dmi"].iloc[-5]) if len(iod) > 5 else None
    else:
        iod_phase, iod_detail, latest, trend = "Sin dato", "", None, None
    iod_spring = season == "SON" or month == 12
    indicators["iod"] = {
        "key": "iod", "name": "IOD", "fullName": "Dipolo del Océano Índico",
        "value": latest, "valueLabel": "DMI semanal", "unit": "°C", "phase": iod_phase, "phaseDetail": iod_detail,
        "phaseCriterion": "BoM: valores sostenidos ≥ +0,4 °C (positivo) o ≤ −0,4 °C (negativo); la declaración de evento corresponde a la BoM",
        "observationDate": iso(i_last["date"]) if i_last is not None else None,
        "observationLabel": f"semana {i_last['start']:%d/%m}–{i_last['date']:%d/%m/%Y}" if i_last is not None else None,
        "trend4w": trend,
        "outlook": (f"Tendencia de 4 semanas: {trend:+.2f} °C. " if trend is not None else "") + "Pronóstico de modelos (BoM/JAMSTEC): no publicado en formato procesable; consultar la fuente.",
        "forecastHorizon": None, "uncertainty": "Sin pronóstico numérico integrado.",
        "status": st_i, "statusDetail": msg_i, "sources": [SOURCES["iod_weekly"].url],
        "images": {"chart": "/public/maps/cv_iod_latest.png"},
        "interpretation": {
            "represents": "Gradiente zonal de anomalías de TSM en el Índico tropical (oeste 50–70°E, 10°S–10°N menos este 90–110°E, 10°S–0°).",
            "current": f"{iod_phase} ({iod_detail}); DMI {latest:+.2f} °C." if latest is not None else "Sin dato.",
            "outlook": "Los eventos IOD suelen decaer a fines de la primavera austral o comienzos del verano." if iod_spring else "Sin pronóstico procesable.",
            "association": ("Un IOD positivo se asocia en primavera a mayor transporte de humedad y anomalías húmedas en la Cuenca del Plata (Chan et al., 2008; Sena y Magnusdottir, 2021), "
                            "y puede reforzar el tren de ondas asociado a El Niño (Andrian et al., 2024). La relación con Córdoba y Cuyo es más débil y dependiente de la estación."),
            "uncertainty": "Asociación estacional (principalmente SON) y entrelazada con ENOS; fuera de la primavera no hay asociación robusta documentada.",
            "doNotInfer": "No implica lluvias por sí solo ni puede separarse de ENOS sin un análisis específico.",
        },
    }

    # ---------------- MJO
    m_last = rmm.iloc[-1] if rmm is not None else None
    st_m, msg_m = status_for(j_info, m_last["date"] if m_last is not None else None, "mjo_rmm", today)
    if m_last is not None:
        amp = float(m_last["amplitude"])
        active = amp >= 1.0
        mjo_phase = f"Fase {int(m_last['phase'])} ({MJO_REGION[int(m_last['phase'])]})"
        mjo_state = "Activa" if active else "Débil o inactiva"
        days_active = consecutive(rmm["amplitude"].tolist(), lambda v: v >= 1.0)
    else:
        amp, mjo_phase, mjo_state, days_active = None, "Sin dato", "Sin dato", 0
    indicators["mjo"] = {
        "key": "mjo", "name": "MJO", "fullName": "Oscilación de Madden–Julian",
        "value": amp, "valueLabel": "Amplitud RMM", "unit": "", "phase": f"{mjo_state} · {mjo_phase}" if m_last is not None else "Sin dato",
        "rmm1": float(m_last["rmm1"]) if m_last is not None else None, "rmm2": float(m_last["rmm2"]) if m_last is not None else None,
        "phaseNumber": int(m_last["phase"]) if m_last is not None else None, "activeDays": days_active,
        "phaseCriterion": "Activa si la amplitud RMM ≥ 1 (Wheeler y Hendon, 2004)",
        "method": m_last["method"] if m_last is not None else None,
        "observationDate": iso(m_last["date"]) if m_last is not None else None,
        "outlook": "Trayectoria pronosticada: la BoM y la CPC la publican solo como imagen; no se integra numéricamente.",
        "forecastHorizon": None, "uncertainty": "Sin pronóstico numérico integrado; la predictibilidad útil de la MJO suele ser de 2 a 4 semanas.",
        "status": st_m, "statusDetail": msg_m, "sources": [SOURCES["mjo_rmm"].url],
        "images": {"chart": "/public/maps/cv_mjo_latest.png"},
        "interpretation": {
            "represents": "Pulso de convección tropical que se propaga hacia el este en 30–60 días, descrito por los índices RMM1/RMM2 y 8 fases.",
            "current": (f"{mjo_state}; {mjo_phase}; amplitud {amp:.2f}" + (f", activa hace {days_active} día(s) consecutivo(s)." if days_active else ".")) if amp is not None else "Sin dato.",
            "outlook": "Sin pronóstico numérico integrado.",
            "association": ("La MJO modula la lluvia en Sudamérica, con mayor influencia en la estación cálida, y modula la actividad del patrón SIS "
                            "(dipolo SACZ–sudeste de Sudamérica) (Alvarez et al., 2016; 2017). El signo del efecto depende de la fase y la estación."),
            "uncertainty": "La relación fase–lluvia regional es estadística y de baja confianza para un evento aislado.",
            "doNotInfer": "No se infieren lluvias intensas ni sequía a partir de una fase aislada.",
        },
    }

    # ---------------- SAM
    s_last = sam.iloc[-1] if sam is not None else None
    st_s, msg_s = status_for(s_info, s_last["date"] if s_last is not None else None, "sam_daily", today)
    if sam is not None:
        mean7 = float(sam["sam"].tail(7).mean())
        sam_phase = "Positiva (≥ +1)" if mean7 >= 1 else "Negativa (≤ −1)" if mean7 <= -1 else ("Neutral, con signo positivo" if mean7 > 0 else "Neutral, con signo negativo")
    else:
        mean7, sam_phase = None, "Sin dato"
    sam_outlook, gefs_summary = "Pronóstico GEFS no disponible.", None
    if gefs is not None:
        init = gefs["time"].max()
        by_lead = {}
        for lead in (7, 14):
            sub = gefs[gefs["lead"] == lead]["aao_index"]
            if len(sub):
                by_lead[lead] = {"median": float(sub.median()), "p10": float(sub.quantile(0.1)), "p90": float(sub.quantile(0.9)),
                                 "fracAbove1": float((sub >= 1).mean()), "fracBelowMinus1": float((sub <= -1).mean()), "members": int(len(sub))}
        gefs_summary = {"init": iso(init), "leads": by_lead}
        parts = []
        for lead, val in by_lead.items():
            parts.append(f"+{lead} d: mediana {val['median']:+.2f} (P10 {val['p10']:+.2f} / P90 {val['p90']:+.2f}); {val['fracAbove1'] * 100:.0f} % de miembros ≥ +1 y {val['fracBelowMinus1'] * 100:.0f} % ≤ −1")
        sam_outlook = f"GEFS (inicializado {init:%d/%m/%Y}, {by_lead.get(7, {}).get('members', '?')} miembros): " + "; ".join(parts) + ". Fracciones de miembros, no probabilidades calibradas."
        st_g, msg_g = status_for(g_info, init, "sam_daily", today)
    else:
        st_g, msg_g = "Error", g_info.get("error")
    indicators["sam"] = {
        "key": "sam", "name": "SAM", "fullName": "Modo Anular del Sur / Oscilación Antártica",
        "value": float(s_last["sam"]) if s_last is not None else None, "valueLabel": "AAO diario (CDAS)", "mean7": mean7, "unit": "",
        "phase": sam_phase, "phaseCriterion": "Media de 7 días; BoM: valores sostenidos > +1 (positivo) o < −1 (negativo)",
        "observationDate": iso(s_last["date"]) if s_last is not None else None,
        "outlook": sam_outlook, "forecast": gefs_summary, "forecastHorizon": "15 días (GEFS)" if gefs is not None else None,
        "uncertainty": "Conjunto GEFS sin calibrar; la predictibilidad del SAM decae rápidamente después de la segunda semana.",
        "status": worst(st_s, st_g) if s_last is not None else st_s, "statusDetail": "; ".join(m for m in (msg_s, msg_g) if m) or None,
        "sources": [SOURCES["sam_daily"].url, SOURCES["sam_gefs"].url], "images": {"chart": "/public/maps/cv_sam_latest.png"},
        "interpretation": {
            "represents": "Desplazamiento meridional del cinturón de vientos del oeste del hemisferio sur (positivo: hacia el polo; negativo: hacia el ecuador).",
            "current": f"{sam_phase}; media de 7 días {mean7:+.2f}; último valor diario {s_last['sam']:+.2f} ({s_last['date']:%d/%m/%Y})." if s_last is not None else "Sin dato.",
            "outlook": sam_outlook,
            "association": ("En primavera, durante las últimas décadas, la fase positiva se asoció a una anomalía anticiclónica sobre el sur de Sudamérica, con menor convergencia de humedad "
                            "y menos precipitación en el sudeste de Sudamérica (Litoral, NEA, Buenos Aires), y temperaturas más altas en Patagonia y La Pampa (Silvestri y Vera, 2009). "
                            "La fase negativa favorece trayectorias de ciclones más al norte y mayor actividad frontal sobre el sudeste de Sudamérica."),
            "uncertainty": "Relación no estacionaria (cambió entre décadas) y dependiente del mes; en octubre se documentaron señales opuestas.",
            "doNotInfer": "No se atribuyen efectos regionales deterministas al SAM.",
        },
    }

    # ---------------- SIS (CIMA)
    sis_last = sis.iloc[-1] if sis is not None else None
    st_sis, msg_sis = status_for(sis_info, sis_last["date"] if sis_last is not None else None, "sis_cima", today)
    if sis is not None:
        sis_val = float(sis_last["sis"])
        events = sis_events(sis)
        ongoing = events[-1] if events and events[-1]["end"] == sis_last["date"] else None
        if ongoing:
            sis_phase = f"Evento {ongoing['type']} en curso ({ongoing['days']} día(s) con |SIS| > 1)"
        else:
            sis_phase = ("Fase positiva débil" if sis_val > 0 else "Fase negativa débil") + " (|SIS| ≤ 1)"
        recent = [e for e in events if e["end"] >= sis_last["date"] - pd.Timedelta(days=45)]
        recent_txt = "; ".join(f"{e['type']} {e['start']:%d/%m}–{e['end']:%d/%m} ({e['days']} d)" for e in recent) or "sin eventos en los últimos 45 días"
    else:
        sis_val, sis_phase, ongoing, recent_txt = None, "Sin dato", None, ""
    if sis_val is not None and sis_val > 1:
        sis_effect = "Fase positiva intensa: según CIMA favorece rachas de días consecutivos con lluvias más abundantes en el este y nordeste de Argentina y temperaturas relativamente más bajas."
    elif sis_val is not None and sis_val < -1:
        sis_effect = "Fase negativa intensa: según CIMA favorece rachas de días con pocas lluvias o sin lluvia en el este de Argentina y temperaturas relativamente más altas."
    else:
        sis_effect = "Sin fase intensa: no se espera una modulación marcada del SIS."
    indicators["sis"] = {
        "key": "sis", "name": "SIS", "fullName": "Patrón Estacional-Intraestacional de Sudamérica (CIMA)",
        "value": sis_val, "valueLabel": "Índice SIS estandarizado", "unit": "", "phase": sis_phase,
        "phaseCriterion": "CIMA: evento si |SIS| > 1; corto < 5 días, largo ≥ 5 días; positivo = fase lluviosa en el este de Argentina",
        "observationDate": iso(sis_last["date"]) if sis_last is not None else None,
        "recentEvents": recent_txt,
        "outlook": "CIMA no publica pronóstico vigente del índice («No hay pronóstico disponible»). Los valores de los últimos 10 días pueden cambiar por el filtrado.",
        "forecastHorizon": None, "uncertainty": "Últimos 10 días preliminares; sin pronóstico.",
        "status": st_sis, "statusDetail": msg_sis,
        "sources": [SIS_CIMA_PAGE, "https://doi.org/10.1007/s00382-013-1872-z"],
        "images": {"chart": "/public/maps/cv_sis_latest.png"},
        "interpretation": {
            "represents": ("Modo principal de variabilidad intraestacional de la convección en el este de Sudamérica (dipolo SACZ–sudeste de Sudamérica), "
                           "monitoreado por CIMA con un índice estandarizado calculado con datos de NOAA/CPC (Alvarez et al., 2014)."),
            "current": (f"{sis_phase}; SIS {sis_val:+.2f} ({sis_last['date']:%d/%m/%Y}). Eventos recientes: {recent_txt}." if sis_val is not None else "Sin dato."),
            "outlook": "Sin pronóstico publicado por CIMA. Las fases suelen durar 7–20 días en la estación cálida (octubre–abril) y 8–9 días en la fría.",
            "association": ("Según CIMA, la fase positiva favorece rachas de días consecutivos con lluvias abundantes (a veces extremas), con influencia más fuerte en el NEA, "
                            "el este de Paraguay y el sur de Brasil; la fase negativa favorece rachas secas y temperaturas más altas en el este de Argentina. " + sis_effect),
            "uncertainty": "La influencia varía según la fase, la estación y la localidad; la MJO modula la actividad del SIS (Alvarez et al., 2017).",
            "doNotInfer": "No implica milímetros ni fechas de lluvia; los valores recientes son preliminares.",
        },
    }

    # ---------------- tabla y diagnostico integrado
    table = []
    for key in ("enso", "iod", "mjo", "sam", "sis"):
        ind = indicators[key]
        table.append({"indicator": ind["name"], "current": ind["interpretation"]["current"], "outlook": ind["outlook"],
                      "effects": ind["interpretation"]["association"], "status": ind["status"], "observationDate": ind.get("observationDate")})

    signals = []
    if indicators["enso"]["phase"] == "El Niño":
        signals.append(("ENOS", "húmeda", "estacional", "El Niño: señal húmeda documentada para el NEA y el Litoral en primavera-verano."))
    elif indicators["enso"]["phase"] == "La Niña":
        signals.append(("ENOS", "seca", "estacional", "La Niña: señal seca documentada para el NEA y el Litoral en primavera-verano."))
    if iod_spring and indicators["iod"]["phase"].startswith("Positiva"):
        signals.append(("IOD", "húmeda", "estacional", "IOD sobre el umbral positivo en primavera: señal húmeda documentada para la Cuenca del Plata, en parte acoplada a ENOS."))
    elif iod_spring and indicators["iod"]["phase"].startswith("Negativa"):
        signals.append(("IOD", "seca", "estacional", "IOD bajo el umbral negativo en primavera: señal seca de baja confianza para la Cuenca del Plata."))
    if mean7 is not None and (season == "SON" or month == 12):
        if mean7 >= 1:
            signals.append(("SAM", "seca", "subestacional", "SAM positivo en primavera: en décadas recientes se asoció a menor precipitación en el sudeste de Sudamérica (relación no estacionaria)."))
        elif mean7 <= -1:
            signals.append(("SAM", "húmeda", "subestacional", "SAM negativo: favorece actividad frontal sobre el sudeste de Sudamérica (relación no estacionaria)."))
    if sis_val is not None and sis_val > 1:
        signals.append(("SIS", "húmeda", "intraestacional", "SIS en fase positiva intensa: CIMA documenta rachas lluviosas en el este y nordeste de Argentina."))
    elif sis_val is not None and sis_val < -1:
        signals.append(("SIS", "seca", "intraestacional", "SIS en fase negativa intensa: CIMA documenta rachas secas y más cálidas en el este de Argentina."))
    wet = [s for s in signals if s[1] == "húmeda"]
    dry = [s for s in signals if s[1] == "seca"]
    if wet and dry:
        coherence = "Señales potencialmente contrapuestas: " + ", ".join(s[0] for s in wet) + " (húmeda) frente a " + ", ".join(s[0] for s in dry) + " (seca)."
    elif wet:
        coherence = "Señales compatibles: " + ", ".join(s[0] for s in wet) + " apuntan a la misma asociación climatológica húmeda."
    elif dry:
        coherence = "Señales compatibles: " + ", ".join(s[0] for s in dry) + " apuntan a la misma asociación climatológica seca."
    else:
        coherence = "No hay señales con asociación climatológica documentada para la estación actual."
    mjo_note = (f"MJO {mjo_state.lower()} en {mjo_phase[0].lower() + mjo_phase[1:]}: puede modular la lluvia a escala de 1–4 semanas; el signo depende de la fase y la estación y no se asigna automáticamente."
                if amp is not None else "MJO sin dato.")
    integrated = {
        "season": season, "month": MESES_ES[month - 1],
        "signals": [{"indicator": s[0], "sign": s[1], "timescale": s[2], "text": s[3]} for s in signals],
        "coherence": coherence,
        "subseasonal": mjo_note,
        "timescales": "ENOS e IOD actúan a escala estacional (meses); SAM y MJO a escala subestacional (días a semanas); SIS es intraestacional (fases de 1 a 3 semanas) y suele dominar la variabilidad de las rachas lluviosas o secas dentro de una estación.",
        "confidence": ("Confianza respaldada: alta para el estado de ENOS (índice y probabilidades oficiales CPC); media para el estado de IOD, SAM, MJO y SIS (índices observados sin pronóstico oficial integrado; SIS con últimos días preliminares); "
                       "baja para cualquier inferencia sobre lluvia local a partir de estos índices."),
        "limits": ("No se suman índices ni se calculan probabilidades combinadas: no existe aquí un modelo estadístico validado para hacerlo. "
                   "Varias señales en la misma dirección no implican necesariamente más precipitación. Los milímetros y fechas de lluvia requieren los pronósticos meteorológicos "
                   "(ver «Resistencia · precipitación y tiempo esperado») y los pronósticos estacionales oficiales del SMN."),
    }

    return {
        "generatedAt": now_utc().isoformat(),
        "module": "Teleconexiones y Variabilidad Climática — Argentina y NEA",
        "indicators": indicators, "table": table, "integrated": integrated,
        "sources": {k: v[1] for k, v in got.items()},
        "references": [
            "Wheeler, M. C. y Hendon, H. H. (2004). Mon. Wea. Rev. 132, 1917–1932.",
            "Chan, S. C., Behera, S. K. y Yamagata, T. (2008). Indian Ocean Dipole influence on South American rainfall. GRL 35, L14S12.",
            "Silvestri, G. y Vera, C. (2009). Nonstationary impacts of the southern annular mode on Southern Hemisphere climate. J. Climate 22, 6142–6148.",
            "Alvarez, M. S., Vera, C. S., Kiladis, G. N. y Liebmann, B. (2016). Influence of the Madden Julian Oscillation on precipitation and surface air temperature in South America. Clim. Dyn. 46, 245–262.",
            "Alvarez, M. S., Vera, C. S. y Kiladis, G. N. (2017). MJO modulating the activity of the leading mode of intraseasonal variability in South America. Atmosphere 8, 232.",
            "Grimm, A. M., Barros, V. R. y Doyle, M. E. (2000). Climate variability in southern South America associated with El Niño and La Niña events. J. Climate 13, 35–58.",
            "Sena, A. C. T. y Magnusdottir, G. (2021). Influence of the Indian Ocean Dipole on the large-scale circulation in South America. J. Climate 34(15).",
            "Andrian, L. G., Osman, M. y Vera, C. S. (2024). The role of the IOD in modulating the austral spring ENSO teleconnection (preprint EGUsphere).",
            "Alvarez, M. S., Vera, C. S., Kiladis, G. N. y Liebmann, B. (2014). Intraseasonal variability in South America during the cold season. Clim. Dyn. 42, 3253–3269 (índice SIS; monitoreo CIMA: http://climar.cima.fcen.uba.ar/Msis.php).",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", default=str(DEFAULT_WORKDIR))
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--offline", action="store_true", help="Usar solo el cache local (pruebas)")
    parser.add_argument("--output", default=str(OUT_JSON))
    parser.add_argument("--maps-dir", default=None, help="Directorio de imagenes (solo pruebas)")
    args = parser.parse_args()
    if args.maps_dir:
        global MAPS
        MAPS = Path(args.maps_dir).resolve()
    payload = build(args)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, out)
    states = {k: v["status"] for k, v in payload["indicators"].items()}
    print("Modulo teleconexiones generado: " + str(out))
    print("Estado por indicador: " + "; ".join(f"{k}={v}" for k, v in states.items()))
    # Codigo 0 si al menos un indicador tiene datos; los fallos parciales quedan en el JSON.
    if all(v in ("Error", "Pendiente") for v in states.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
