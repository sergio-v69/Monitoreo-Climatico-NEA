#!/usr/bin/env python3
"""Generate ENOS-SAM-AR monitoring graphics for the local dashboard."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from generate_moisture_transport_map import (
    DEFAULT_GRIB,
    compute_ivt,
    latest_source_file,
    open_grib,
)
from generate_south_america_context_map import ROOT, argentina_geometry


# 2026-11-17: ersst5.nino.mth.91-20.ascii quedo congelado en 2026-06 (la CPC migro a ERSSTv6 y RONI) y
# norm.daily.aao.index.b790101.current.ascii se actualiza con demora. Se usan las series vigentes de la CPC.
NINO_URL = "https://www.cpc.ncep.noaa.gov/data/indices/Rnino34.ascii.txt"
AAO_URL = "https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.aao.cdas.z700.19790101_current.csv"
MS_TO_KMH = 3.6
PLATA_DOMAIN = (-66.5, -47.0, -38.0, -18.0)
NEA_DOMAIN = (-64.5, -52.0, -31.5, -21.0)
# Auditoria 2026-11-17: antiguedad maxima admitida antes de marcar un indice como vencido.
# Niño 3.4 mensual (fecha nominal dia 15) suele publicarse a inicios del mes siguiente;
# AAO diario CPC suele tener pocos dias de demora.
NINO_MAX_AGE_DAYS = 75
AAO_MAX_AGE_DAYS = 10


def data_freshness(latest: pd.Timestamp, max_age_days: int) -> tuple[str, int]:
    age = (pd.Timestamp(datetime.now(timezone.utc).date()) - pd.Timestamp(latest).normalize()).days
    return ("vencido" if age > max_age_days else "actualizado"), int(age)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate ENOS/SAM/AR monitoring graphics")
    parser.add_argument("--source-file", default="", help="Optional ECMWF q/u/v pressure-level GRIB")
    parser.add_argument("--output-dir", default=str(ROOT / "public" / "maps"), help="Output map directory")
    parser.add_argument("--metadata-output", default=str(ROOT / "public" / "data" / "teleconnection_ar_monitor_latest.json"))
    parser.add_argument("--workdir", default=str(ROOT / "work" / "teleconnections"), help="Cache directory")
    return parser.parse_args()


def fetch_text(url: str, cache: Path) -> str:
    cache.parent.mkdir(parents=True, exist_ok=True)
    try:
        request = Request(url, headers={"User-Agent": "VP200-Argentina-Teleconnection-Monitor/1.0"})
        with urlopen(request, timeout=45) as response:
            text = response.read().decode("utf-8", errors="replace")
        cache.write_text(text, encoding="utf-8")
        return text
    except Exception:
        if cache.exists():
            print(f"WARNING: no se pudo descargar {url}. Uso cache local {cache.name}.")
            return cache.read_text(encoding="utf-8")
        raise


def read_nino34(text: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines():
        parts = line.split()
        # Rnino34.ascii.txt: YR MTH ANOM (Niño 3.4 relativo mensual, ERSSTv6, base 1991-2020).
        # Se conserva compatibilidad con el formato anterior de 10 columnas (ERSSTv5).
        if len(parts) not in (3, 10) or not parts[0].isdigit():
            continue
        year, month = int(parts[0]), int(parts[1])
        rows.append({"date": pd.Timestamp(year=year, month=month, day=15), "nino34": float(parts[-1])})
    if not rows:
        raise ValueError("No se pudieron leer datos Niño 3.4 CPC.")
    df = pd.DataFrame(rows).sort_values("date")
    df["oni_like"] = df["nino34"].rolling(3, min_periods=3).mean()
    return df


def read_aao(text: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines():
        parts = line.replace(",", " ").split()
        if len(parts) != 4 or not parts[0].isdigit():
            continue
        rows.append(
            {
                "date": pd.Timestamp(year=int(parts[0]), month=int(parts[1]), day=int(parts[2])),
                "aao": float(parts[3]),
            }
        )
    if not rows:
        raise ValueError("No se pudieron leer datos AAO/SAM CPC.")
    df = pd.DataFrame(rows).sort_values("date")
    df["aao_15d"] = df["aao"].rolling(15, min_periods=5).mean()
    return df


def classify_enso(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "Sin dato"
    if value >= 0.5:
        return "El Nino"
    if value <= -0.5:
        return "La Nina"
    return "Neutral"


def classify_sam(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "Sin dato"
    if value >= 0.7:
        return "SAM positivo"
    if value <= -0.7:
        return "SAM negativo"
    return "SAM cercano a neutral"


def risk_label(enso: float | None, sam: float | None) -> tuple[str, str]:
    enso_phase = classify_enso(enso)
    sam_phase = classify_sam(sam)
    if enso_phase == "El Nino" and sam_phase == "SAM negativo":
        return "Riesgo hidroclimatico alto", "El Niño + SAM negativo favorece acoplamiento tropical-extratropical y mayor ingreso frontal/AR."
    if enso_phase == "La Nina" and sam_phase == "SAM positivo":
        return "Riesgo de deficit alto", "La Niña + SAM positivo tiende a desplazar frentes al sur y limitar ingresos humedos al NEA."
    if enso_phase == "El Nino" or sam_phase == "SAM negativo":
        return "Vigilancia aumentada", "Una de las dos teleconexiones esta en fase potencialmente humeda para SESA/NEA."
    return "Vigilancia normal", "La configuracion de gran escala no muestra, por si sola, acoplamiento extremo ENOS-SAM."


def select_domain(data, domain: tuple[float, float, float, float]):
    lon0, lon1, lat0, lat1 = domain
    lat_slice = slice(lat1, lat0) if data.lat.values[0] > data.lat.values[-1] else slice(lat0, lat1)
    return data.sel(lon=slice(lon0, lon1), lat=lat_slice)


def get_level(ds, var: str, level: int):
    data = ds[var]
    if "step" in data.dims:
        data = data.mean("step", skipna=True)
    level_name = "isobaricInhPa" if "isobaricInhPa" in data.dims else "level"
    data = data.sel({level_name: level}, method="nearest")
    return data.squeeze()


def ar_category(ivt_max: float) -> str:
    if ivt_max >= 1250:
        return "AR Cat 5 potencial"
    if ivt_max >= 1000:
        return "AR Cat 4 potencial"
    if ivt_max >= 750:
        return "AR Cat 3 potencial"
    if ivt_max >= 500:
        return "AR Cat 2 potencial"
    if ivt_max >= 250:
        return "AR Cat 1 potencial"
    return "Sin umbral AR"


def plot_indices(nino: pd.DataFrame, aao: pd.DataFrame, output: Path) -> dict:
    nino_recent = nino.tail(72)
    aao_recent = aao.tail(180)
    latest_nino = float(nino["oni_like"].dropna().iloc[-1])
    latest_nino_monthly = float(nino["nino34"].iloc[-1])
    latest_aao = float(aao["aao"].iloc[-1])
    latest_aao_15d = float(aao["aao_15d"].dropna().iloc[-1])
    risk, risk_note = risk_label(latest_nino, latest_aao_15d)
    nino_date = nino["date"].iloc[-1]
    aao_date = aao["date"].iloc[-1]
    nino_status, nino_age = data_freshness(nino_date, NINO_MAX_AGE_DAYS)
    aao_status, aao_age = data_freshness(aao_date, AAO_MAX_AGE_DAYS)
    nino_flag = f" · VENCIDO (ultimo dato {nino_date:%Y-%m})" if nino_status == "vencido" else f" · dato {nino_date:%Y-%m}"
    aao_flag = f" · VENCIDO (ultimo dato {aao_date:%Y-%m-%d})" if aao_status == "vencido" else f" · dato {aao_date:%Y-%m-%d}"
    if nino_status == "vencido":
        print(f"WARNING: Niño 3.4 vencido: ultimo dato {nino_date.date()} ({nino_age} dias). La fase ENOS no representa condiciones actuales.")
    if aao_status == "vencido":
        print(f"WARNING: AAO vencido: ultimo dato {aao_date.date()} ({aao_age} dias).")

    fig = plt.figure(figsize=(14.8, 8.2), facecolor="#f8fafc")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.82], hspace=0.32, wspace=0.22)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axhspan(0.5, 3, color="#ef4444", alpha=0.08)
    ax1.axhspan(-3, -0.5, color="#2563eb", alpha=0.08)
    ax1.axhline(0, color="#334155", linewidth=0.8)
    ax1.axhline(0.5, color="#dc2626", linewidth=0.9, linestyle="--")
    ax1.axhline(-0.5, color="#2563eb", linewidth=0.9, linestyle="--")
    ax1.plot(nino_recent["date"], nino_recent["nino34"], color="#f97316", linewidth=1.15, label="Niño 3.4 mensual")
    ax1.plot(nino_recent["date"], nino_recent["oni_like"], color="#7c2d12", linewidth=2.3, label="Media 3 meses")
    ax1.set_title("ENOS · Niño 3.4 relativo CPC/ERSSTv6", loc="left", weight="bold")
    ax1.set_ylabel("Anomalia SST (°C)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", frameon=False)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axhspan(0.7, 5, color="#64748b", alpha=0.09)
    ax2.axhspan(-5, -0.7, color="#0ea5e9", alpha=0.10)
    ax2.axhline(0, color="#334155", linewidth=0.8)
    ax2.axhline(0.7, color="#64748b", linewidth=0.9, linestyle="--")
    ax2.axhline(-0.7, color="#0ea5e9", linewidth=0.9, linestyle="--")
    ax2.plot(aao_recent["date"], aao_recent["aao"], color="#94a3b8", linewidth=0.8, alpha=0.72, label="AAO diario")
    ax2.plot(aao_recent["date"], aao_recent["aao_15d"], color="#0f172a", linewidth=2.2, label="Media 15 dias")
    ax2.set_title("SAM/AAO · CPC diario", loc="left", weight="bold")
    ax2.set_ylabel("Indice normalizado")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper left", frameon=False)

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.axhline(0, color="#475569", linewidth=1)
    ax3.axvline(0, color="#475569", linewidth=1)
    ax3.fill_between([-3, 0], 0, 3, color="#fef3c7", alpha=0.65)
    ax3.fill_between([0, 3], -3, 0, color="#fee2e2", alpha=0.68)
    ax3.fill_between([-3, 0], -3, 0, color="#e0f2fe", alpha=0.6)
    ax3.fill_between([0, 3], 0, 3, color="#f1f5f9", alpha=0.85)
    ax3.scatter([latest_nino], [latest_aao_15d], s=150, color="#0f766e", edgecolor="white", linewidth=1.5, zorder=5)
    ax3.set_xlim(-2.6, 2.6)
    ax3.set_ylim(-2.6, 2.6)
    ax3.set_xlabel("Niño 3.4 media 3 meses (°C)")
    ax3.set_ylabel("SAM/AAO media 15 dias")
    ax3.set_title("Matriz de fase ENOS-SAM", loc="left", weight="bold")
    ax3.grid(True, alpha=0.20)
    ax3.text(1.35, -2.25, "El Nino + SAM (-)\nmayor vigilancia humeda", ha="center", fontsize=9, color="#7f1d1d")
    ax3.text(-1.35, 2.0, "La Nina + SAM (+)\ndeficit favorecido", ha="center", fontsize=9, color="#1e3a8a")

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis("off")
    lines = [
        ("Estado compuesto", risk),
        ("Niño 3.4 mensual", f"{latest_nino_monthly:+.2f} °C{nino_flag}"),
        ("Niño 3.4 media 3 meses", f"{latest_nino:+.2f} °C · {classify_enso(latest_nino)}"),
        ("SAM/AAO diario", f"{latest_aao:+.2f}{aao_flag}"),
        ("SAM/AAO media 15 dias", f"{latest_aao_15d:+.2f} · {classify_sam(latest_aao_15d)}"),
        ("Lectura", risk_note),
    ]
    y = 0.98
    for label, value in lines:
        ax4.text(0.02, y, label, fontsize=9.5, color="#0f766e", weight="bold", transform=ax4.transAxes)
        ax4.text(0.02, y - 0.085, value, fontsize=12 if label != "Lectura" else 10.2, color="#0f172a", wrap=True, transform=ax4.transAxes)
        y -= 0.18 if label != "Lectura" else 0.24

    fig.suptitle("Monitor de teleconexiones: ENOS + SAM/AAO", x=0.04, ha="left", fontsize=18, weight="bold")
    fig.text(0.04, 0.025, "Fuentes: NOAA/CPC Niño 3.4 relativo (ERSSTv6) y AAO diario CDAS. Umbrales operativos simples; no reemplazan diagnostico dinamico completo.", fontsize=9, color="#475569")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return {
        "nino34Monthly": latest_nino_monthly,
        "nino34ThreeMonth": latest_nino,
        "aaoDaily": latest_aao,
        "aao15Day": latest_aao_15d,
        "ensoPhase": classify_enso(latest_nino),
        "samPhase": classify_sam(latest_aao_15d),
        "compoundRisk": risk,
        "compoundRiskNote": risk_note,
        "ninoLatestDate": str(nino["date"].iloc[-1].date()),
        "aaoLatestDate": str(aao["date"].iloc[-1].date()),
        "ninoAgeDays": nino_age,
        "ninoStatus": nino_status,
        "ninoMaxAgeDays": NINO_MAX_AGE_DAYS,
        "aaoAgeDays": aao_age,
        "aaoStatus": aao_status,
        "aaoMaxAgeDays": AAO_MAX_AGE_DAYS,
    }


def plot_ar_sallj(ds, output: Path) -> dict:
    ivt, qu, qv, metadata = compute_ivt(ds)
    ivt_plata = select_domain(ivt, PLATA_DOMAIN)
    ivt_nea = select_domain(ivt, NEA_DOMAIN)
    max_plata = float(np.nanmax(ivt_plata.values))
    max_nea = float(np.nanmax(ivt_nea.values))

    u850 = get_level(ds, "u", 850)
    v850 = get_level(ds, "v", 850)
    wind850 = np.hypot(u850, v850) * MS_TO_KMH
    wind850 = wind850.rename("wind850")
    wind_plata = select_domain(wind850, PLATA_DOMAIN)
    max_wind = float(np.nanmax(wind_plata.values))

    domain = (-82, -42, -42, -10)
    data = select_domain(ivt, domain)
    uvec = select_domain(qu, domain)
    vvec = select_domain(qv, domain)
    wind = select_domain(wind850, domain)

    fig = plt.figure(figsize=(12.6, 10.0), facecolor="#f8fafc")
    ax = fig.add_axes([0.055, 0.14, 0.78, 0.76], projection=ccrs.PlateCarree())
    ax.set_extent(domain, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#e8f3f6", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f3ede1", alpha=0.72, zorder=0.5)

    ivt_levels = [0, 150, 250, 500, 750, 1000, 1250, 1500]
    cf = ax.contourf(data.lon, data.lat, data, levels=ivt_levels, cmap="YlGnBu", extend="max", transform=ccrs.PlateCarree(), zorder=2)
    cs = ax.contour(data.lon, data.lat, data, levels=[250, 500, 750, 1000, 1250], colors="#0f172a", linewidths=[0.6, 0.9, 1.1, 1.3, 1.5], transform=ccrs.PlateCarree(), zorder=4)
    ax.clabel(cs, inline=True, fmt="%d", fontsize=8)
    ws = ax.contour(wind.lon, wind.lat, wind, levels=[25, 35, 45, 55], colors=["#f59e0b", "#ea580c", "#dc2626", "#7f1d1d"], linewidths=1.05, transform=ccrs.PlateCarree(), zorder=5)
    ax.clabel(ws, inline=True, fmt="%d km/h", fontsize=8)

    step_lat = max(1, int(len(data.lat) / 20))
    step_lon = max(1, int(len(data.lon) / 24))
    ax.quiver(data.lon.values[::step_lon], data.lat.values[::step_lat], uvec.values[::step_lat, ::step_lon], vvec.values[::step_lat, ::step_lon], transform=ccrs.PlateCarree(), color="#0f172a", alpha=0.62, width=0.002, scale=16000, zorder=6)

    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.7, edgecolor="#172526", zorder=7)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.48, edgecolor="#334155", zorder=7)
    ax.add_geometries([argentina_geometry()], ccrs.PlateCarree(), facecolor="none", edgecolor="#020617", linewidth=2.0, zorder=8)

    for lon0, lon1, lat0, lat1, label, color in [
        (*PLATA_DOMAIN, "Cuenca del Plata", "#7c2d12"),
        (*NEA_DOMAIN, "NEA", "#0f766e"),
    ]:
        ax.plot([lon0, lon1, lon1, lon0, lon0], [lat0, lat0, lat1, lat1, lat0], color=color, linewidth=1.8, transform=ccrs.PlateCarree(), zorder=9)
        ax.text(lon0 + 0.5, lat1 - 0.8, label, color=color, fontsize=9, weight="bold", transform=ccrs.PlateCarree(), zorder=9)

    gl = ax.gridlines(draw_labels=True, linewidth=0.35, linestyle="--", color="#64748b", alpha=0.45)
    gl.top_labels = False
    gl.right_labels = False

    cax = fig.add_axes([0.86, 0.24, 0.025, 0.54])
    cbar = fig.colorbar(cf, cax=cax)
    cbar.set_label("IVT (kg m⁻¹ s⁻¹)")

    fig.text(0.055, 0.945, "Ríos atmosfericos y SALLJ · diagnostico operativo", fontsize=17, weight="bold")
    fig.text(0.055, 0.918, f"Init: {metadata.get('init') or 'no disponible'} UTC | Validez: {metadata.get('valid') or 'no disponible'} | Fuente: ECMWF Open Data", fontsize=10)
    fig.text(0.055, 0.055, f"Max IVT Plata: {max_plata:.0f} kg m⁻¹ s⁻¹ ({ar_category(max_plata)}) | Max IVT NEA: {max_nea:.0f} kg m⁻¹ s⁻¹ | Max viento 850 hPa Plata: {max_wind:.0f} km/h", fontsize=10.5, weight="bold")
    fig.text(0.055, 0.030, "Sombreado/contornos negros: IVT. Contornos naranja-rojo: viento 850 hPa como aproximacion SALLJ. Categoria AR requiere duracion y geometria; aqui es potencial por magnitud.", fontsize=8.8, color="#475569")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return {
        "init": metadata.get("init") or None,
        "valid": metadata.get("valid") or None,
        "ivtMaxPlata": max_plata,
        "ivtMaxNea": max_nea,
        "salljMax850KmhPlata": max_wind,
        "arCategoryPlata": ar_category(max_plata),
    }


def plot_compound_summary(index_meta: dict, ar_meta: dict, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.8, 7.0), facecolor="#f8fafc")
    ax.axis("off")

    ivt = ar_meta["ivtMaxPlata"]
    sallj = ar_meta["salljMax850KmhPlata"]
    score = 0
    score += 2 if index_meta["ensoPhase"] == "El Nino" else -1 if index_meta["ensoPhase"] == "La Nina" else 0
    score += 2 if index_meta["samPhase"] == "SAM negativo" else -1 if index_meta["samPhase"] == "SAM positivo" else 0
    score += 2 if ivt >= 500 else 1 if ivt >= 250 else 0
    score += 2 if sallj >= 65 else 1 if sallj >= 45 else 0
    level = "Alto" if score >= 6 else "Moderado" if score >= 3 else "Bajo"
    color = "#dc2626" if level == "Alto" else "#d97706" if level == "Moderado" else "#047857"

    ax.text(0.03, 0.92, "Síntesis compuesta ENOS · SAM · AR/SALLJ", fontsize=20, weight="bold", transform=ax.transAxes)
    ax.text(0.03, 0.84, "Lectura integrada para vigilancia hidrometeorologica del NEA y Cuenca del Plata", fontsize=11, color="#475569", transform=ax.transAxes)
    ax.text(0.68, 0.84, f"Nivel: {level}", fontsize=24, weight="bold", color=color, transform=ax.transAxes)

    enso_title = "ENOS · VENCIDO" if index_meta.get("ninoStatus") == "vencido" else "ENOS"
    sam_title = "SAM/AAO · VENCIDO" if index_meta.get("aaoStatus") == "vencido" else "SAM/AAO"
    cards = [
        (enso_title, f"{index_meta['ensoPhase']}\nNiño 3.4 3m: {index_meta['nino34ThreeMonth']:+.2f} °C\nUltimo dato: {index_meta['ninoLatestDate'][:7]}"),
        (sam_title, f"{index_meta['samPhase']}\nAAO 15d: {index_meta['aao15Day']:+.2f}\nUltimo dato: {index_meta['aaoLatestDate']}"),
        ("Río atmosférico", f"{ar_meta['arCategoryPlata']}\nIVT Plata: {ivt:.0f} kg m-1 s-1"),
        ("SALLJ 850 hPa", f"{sallj:.0f} km/h max\nPlata/NEA extendido"),
    ]
    xs = [0.04, 0.28, 0.52, 0.76]
    for x, (title, body) in zip(xs, cards):
        rect = plt.Rectangle((x, 0.47), 0.20, 0.24, transform=ax.transAxes, facecolor="white", edgecolor="#cbd5e1", linewidth=1.1)
        ax.add_patch(rect)
        ax.text(x + 0.015, 0.66, title, fontsize=10, weight="bold", color="#b91c1c" if "VENCIDO" in title else "#0f766e", transform=ax.transAxes)
        ax.text(x + 0.015, 0.50, body, fontsize=12, color="#0f172a", transform=ax.transAxes)

    matrix = [
        ("Mayor riesgo de excesos", "El Niño + SAM negativo + IVT/AR alto + SALLJ activo"),
        ("Vigilancia intermedia", "Una o dos piezas activas, pero sin acoplamiento completo"),
        ("Menor riesgo hidroclimatico", "La Niña/SAM positivo o transporte de humedad debil"),
    ]
    y = 0.34
    for title, body in matrix:
        ax.text(0.05, y, title, fontsize=12, weight="bold", color="#0f172a", transform=ax.transAxes)
        ax.text(0.36, y, body, fontsize=11, color="#475569", transform=ax.transAxes)
        y -= 0.10
    ax.text(0.05, 0.06, "Esta matriz es un semaforo diagnostico: no estima lluvia directa. Debe contrastarse con precipitacion prevista, convergencia, frentes, OLR, suelo y niveles de rios.", fontsize=9.5, color="#475569", transform=ax.transAxes)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    metadata_output = Path(args.metadata_output).resolve()
    workdir = Path(args.workdir).resolve()
    source = Path(args.source_file).resolve() if args.source_file else DEFAULT_GRIB
    if not source.exists():
        source = latest_source_file(ROOT)

    nino = read_nino34(fetch_text(NINO_URL, workdir / "Rnino34.ascii.txt"))
    aao = read_aao(fetch_text(AAO_URL, workdir / "norm.daily.aao.cdas.z700.19790101_current.csv"))
    indices_path = output_dir / "teleconnections_enso_sam_latest.png"
    ar_path = output_dir / "ar_sallj_diagnostic_latest.png"
    summary_path = output_dir / "compound_risk_matrix_latest.png"

    index_meta = plot_indices(nino, aao, indices_path)
    ds = open_grib(source)
    ar_meta = plot_ar_sallj(ds, ar_path)
    plot_compound_summary(index_meta, ar_meta, summary_path)

    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "source": "NOAA/CPC + ECMWF Open Data",
        "indicesImage": "/public/maps/teleconnections_enso_sam_latest.png",
        "arSalljImage": "/public/maps/ar_sallj_diagnostic_latest.png",
        "compoundRiskImage": "/public/maps/compound_risk_matrix_latest.png",
        "ninoUrl": NINO_URL,
        "aaoUrl": AAO_URL,
        "moistureSourceFile": str(source),
        **index_meta,
        **ar_meta,
    }
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Monitor teleconexiones/AR generado: {metadata_output}")


if __name__ == "__main__":
    main()
