#!/usr/bin/env python3
"""Build a reproducible source inventory for the 17 pending teleconnection links."""

from __future__ import annotations

import argparse
import json
import math
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "public" / "maps" / "teleconnection_source_inventory_latest.png"
DEFAULT_METADATA = ROOT / "public" / "data" / "teleconnection_source_inventory_latest.json"


@dataclass(frozen=True)
class SourceCandidate:
    key: str
    label: str
    url: str
    kind: str
    role: str


CONNECTIONS = [
    (1, "ENOS -> Walker", ["nino34", "olr_psl", "era5_pressure"], "parcial", "Niño 3.4 esta integrado; falta diagnostico Walker con OLR, viento/divergencia ecuatorial."),
    (2, "Walker -> MJO", ["olr_psl", "rmm_bom", "mjo_cpc"], "parcial", "RMM/CPC accesibles, pero se requiere evaluar propagacion MJO contra estado de Walker."),
    (3, "ENOS -> A-SAM", ["nino34", "aao_cpc", "era5_pressure"], "pendiente", "AAO convencional no equivale a A-SAM; requiere ERA5 Z700 y descomposicion Campitelli."),
    (4, "IOD -> Sudamerica", ["iod_dmi", "olr_psl", "era5_pressure"], "pendiente", "DMI semanal BoM integrado (modulo teleconexiones); falta cruzar con OLR/geopotencial SON."),
    (5, "Vortice polar -> SAM", ["stratosphere", "aao_cpc"], "pendiente", "AAO disponible; falta viento zonal 10 hPa/60S y flujo de calor 100 hPa."),
    (6, "SAM -> ciclones", ["aao_cpc", "gfs_nomads", "era5_pressure"], "parcial", "SAM y campos GFS/ERA5 disponibles; falta tracking objetivo de ciclones."),
    (7, "A-SAM -> bloqueos", ["era5_pressure", "blocking_index"], "pendiente", "Requiere A-SAM y TMBI/Z500 con persistencia >=4 dias."),
    (8, "Bloqueos -> AR", ["blocking_index", "gfs_nomads"], "parcial", "IVT ya se calcula con GFS; falta diagnostico de bloqueo y persistencia."),
    (9, "Atlantico Sur SST -> SACZ", ["oisst_erddap", "olr_psl"], "parcial", "OISST y OLR son fuentes base; falta indice SACZ continental-oceanico."),
    (10, "SACZ -> SALLJ", ["olr_psl", "gfs_nomads"], "parcial", "GFS 850 hPa y OLR permiten iniciar dipolo SACZ-SALLJ; falta serie/persistencia."),
    (11, "SALLJ -> AR continental", ["gfs_nomads"], "parcial", "El tablero ya calcula IVT y viento 850; falta geometria AR y duracion."),
    (12, "AR -> ciclones/frontogenesis", ["gfs_nomads", "era5_pressure"], "parcial", "Falta frontogenesis Petterssen y tracking de ciclones/frentes."),
    (13, "MJO -> SACZ/NEA", ["rmm_bom", "mjo_cpc", "olr_psl"], "parcial", "RMM BoM vigente integrado (modulo teleconexiones); falta acople cuantitativo con SACZ/OLR."),
    (14, "AR + frontogenesis -> lluvia extrema", ["gfs_nomads", "precip_chirps"], "parcial", "IVT operativo; falta lluvia observada/pronosticada y frontogenesis."),
    (15, "Lluvia extrema -> cuencas", ["precip_chirps", "hydro"], "pendiente", "Requiere precipitacion por cuenca, humedad antecedente y caudales."),
    (16, "Cuencas -> embalses", ["hydro", "reservoirs"], "pendiente", "Requiere niveles, caudales, almacenamiento y erogaciones oficiales."),
    (17, "Atlantico Sur SSTA -> SESA", ["oisst_erddap", "gfs_nomads"], "parcial", "OISST permite avanzar con SSTA; falta acople superficie-atmosfera regional."),
]


SOURCES = [
    SourceCandidate("nino34", "Niño 3.4 relativo ERSSTv6 CPC", "https://www.cpc.ncep.noaa.gov/data/indices/Rnino34.ascii.txt", "ascii", "ENOS mensual"),
    SourceCandidate("aao_cpc", "AAO/SAM diario CPC (CDAS)", "https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.aao.cdas.z700.19790101_current.csv", "csv", "SAM/AAO diario"),
    SourceCandidate("rmm_bom", "MJO RMM BoM", "https://www.bom.gov.au/clim_data/IDCKGEM000/rmm.74toRealtime.txt", "ascii", "MJO diaria"),
    SourceCandidate("mjo_cpc", "MJO CPC pentadal/diario", "https://www.cpc.ncep.noaa.gov/products/precip/CWlink/daily_mjo_index/proj_norm_order.ascii", "ascii", "MJO alternativa"),
    SourceCandidate("olr_psl", "OLR diaria NOAA PSL", "https://psl.noaa.gov/thredds/dodsC/Datasets/interp_OLR/olr.day.mean.nc.html", "opendap", "Conveccion tropical"),
    SourceCandidate("gfs_nomads", "NOAA GFS 0.25 NOMADS", "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl", "service", "Viento, humedad, IVT"),
    SourceCandidate("oisst_erddap", "NOAA OISST v2.1 ERDDAP", "https://upwell.pfeg.noaa.gov/erddap/griddap/ncdcOisst21Agg_LonPM180.html", "erddap", "SST Atlantico/Pacifico"),
    SourceCandidate("cw3e_ar", "CW3E AR catalog", "https://cw3e.ucsd.edu/Projects/ARCatalog/catalog.html", "catalog", "Catalogo de rios atmosfericos"),
    SourceCandidate("era5_pressure", "ERA5 pressure levels CDS", "https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels", "api", "Z, U, V, Q por niveles"),
    SourceCandidate("iod_dmi", "DMI/IOD semanal BoM", "https://www.bom.gov.au/clim_data/IDCK000072/iod_1.txt", "ascii", "IOD/DMI"),
    SourceCandidate("stratosphere", "Estratosfera 10 hPa", "", "missing", "Vortice polar"),
    SourceCandidate("blocking_index", "Indice de bloqueo", "", "missing", "Bloqueos"),
    SourceCandidate("precip_chirps", "Precipitacion observada/estimada", "", "missing", "Lluvia por cuencas"),
    SourceCandidate("hydro", "Caudales cuencas NEA", "", "missing", "Hidrologia"),
    SourceCandidate("reservoirs", "Embalses y erogaciones", "", "missing", "Gestion de crecidas"),
]


STATUS_COLOR = {
    "operativo": "#047857",
    "verificado": "#0f766e",
    "desactualizado": "#b45309",
    "pendiente": "#64748b",
    "error": "#dc2626",
    "sin_fuente": "#7c2d12",
    "parcial": "#d97706",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate source inventory for 17 teleconnection connections")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--metadata-output", default=str(DEFAULT_METADATA))
    parser.add_argument("--timeout", type=int, default=20)
    return parser.parse_args()


def fetch_text(url: str, timeout: int) -> tuple[str, int]:
    request = urllib.request.Request(url, headers={"User-Agent": "VP200-Argentina-source-inventory/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read(3_000_000)
        return data.decode("utf-8", errors="replace"), int(response.status)


def parse_rmm_latest(text: str) -> dict:
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        try:
            year, month, day = int(parts[0]), int(parts[1]), int(parts[2])
            rmm1, rmm2 = float(parts[3]), float(parts[4])
            phase, amplitude = int(float(parts[5])), float(parts[6])
        except ValueError:
            continue
        if year < 1970 or abs(rmm1) > 1e20 or abs(rmm2) > 1e20 or amplitude > 1e20:
            continue
        rows.append((year, month, day, rmm1, rmm2, phase, amplitude))
    if not rows:
        return {}
    year, month, day, rmm1, rmm2, phase, amplitude = rows[-1]
    return {
        "latestDate": f"{year:04d}-{month:02d}-{day:02d}",
        "rmm1": round(rmm1, 3),
        "rmm2": round(rmm2, 3),
        "phase": phase,
        "amplitude": round(amplitude, 3),
    }


def parse_nino_latest(text: str) -> dict:
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) not in (3, 10) or not parts[0].isdigit():
            continue
        try:
            year = int(parts[0])
            month = int(parts[1])
            nino34 = float(parts[-1])
        except ValueError:
            continue
        rows.append((year, month, nino34))
    if not rows:
        return {}
    year, month, nino34 = rows[-1]
    return {"latestDate": f"{year:04d}-{month:02d}", "nino34AnomalyC": round(nino34, 2)}


def parse_aao_latest(text: str) -> dict:
    rows = []
    for line in text.splitlines():
        parts = line.replace(",", " ").split()
        if len(parts) < 4:
            continue
        try:
            year, month, day = int(parts[0]), int(parts[1]), int(parts[2])
            value = float(parts[3])
        except ValueError:
            continue
        rows.append((year, month, day, value))
    if not rows:
        return {}
    year, month, day, value = rows[-1]
    return {"latestDate": f"{year:04d}-{month:02d}-{day:02d}", "aaoIndex": round(value, 3)}


def parse_iod_latest(text: str) -> dict:
    rows = [line.strip().split(",") for line in text.splitlines() if line.strip()[:1].isdigit()]
    rows = [r for r in rows if len(r) == 3]
    if not rows:
        return {}
    end, value = rows[-1][1], rows[-1][2]
    return {"latestDate": f"{end[:4]}-{end[4:6]}-{end[6:8]}", "dmi": float(value)}


def verify_source(source: SourceCandidate, timeout: int) -> dict:
    if not source.url:
        return {
            "key": source.key,
            "label": source.label,
            "url": source.url,
            "role": source.role,
            "status": "sin_fuente",
            "message": "Falta definir endpoint exacto y reproducible.",
        }
    try:
        text, http_status = fetch_text(source.url, timeout)
    except urllib.error.HTTPError as exc:
        return {
            "key": source.key,
            "label": source.label,
            "url": source.url,
            "role": source.role,
            "status": "error",
            "httpStatus": exc.code,
            "message": f"HTTP {exc.code}",
        }
    except Exception as exc:
        return {
            "key": source.key,
            "label": source.label,
            "url": source.url,
            "role": source.role,
            "status": "error",
            "message": str(exc)[:180],
        }

    details = {}
    if source.key == "rmm_bom":
        details = parse_rmm_latest(text)
    elif source.key == "nino34":
        details = parse_nino_latest(text)
    elif source.key == "aao_cpc":
        details = parse_aao_latest(text)
    elif source.key == "iod_dmi":
        details = parse_iod_latest(text)

    status = "operativo" if details else "verificado"
    freshness = freshness_status(source.key, details.get("latestDate"))
    if status == "operativo" and freshness["freshnessStatus"] == "desactualizado":
        status = "desactualizado"
    return {
        "key": source.key,
        "label": source.label,
        "url": source.url,
        "role": source.role,
        "status": status,
        "httpStatus": http_status,
        "bytesSampled": len(text.encode("utf-8", errors="replace")),
        "message": freshness["message"] if details else "Fuente accesible; pendiente parser especifico.",
        **details,
        **freshness,
    }


def freshness_status(key: str, latest_date: str | None) -> dict:
    if not latest_date:
        return {"freshnessStatus": "sin_fecha", "message": "Fuente accesible; no se extrajo fecha valida."}
    try:
        if len(latest_date) == 7:
            stamp = datetime.fromisoformat(f"{latest_date}-15T00:00:00+00:00")
        else:
            stamp = datetime.fromisoformat(f"{latest_date}T00:00:00+00:00")
    except ValueError:
        return {"freshnessStatus": "sin_fecha", "message": "Fuente accesible; fecha no parseable."}
    age_days = (datetime.now(timezone.utc) - stamp).days
    max_age = 90 if key == "nino34" else 20
    if age_days > max_age:
        return {
            "freshnessStatus": "desactualizado",
            "ageDays": age_days,
            "message": f"Fuente accesible, pero el ultimo dato tiene {age_days} dias; no usar como monitoreo vigente.",
        }
    return {
        "freshnessStatus": "vigente",
        "ageDays": age_days,
        "message": f"Fuente accesible; ultimo dato vigente ({age_days} dias).",
    }


def summarize_connections(source_status: dict[str, dict]) -> list[dict]:
    rows = []
    for number, name, keys, baseline, note in CONNECTIONS:
        statuses = [source_status.get(key, {}).get("status", "sin_fuente") for key in keys]
        if all(status == "operativo" for status in statuses):
            status = "operativo" if baseline != "pendiente" else "parcial"
        elif any(status in {"operativo", "verificado", "desactualizado"} for status in statuses):
            status = "parcial"
        elif any(status == "error" for status in statuses):
            status = "error"
        else:
            status = "pendiente"
        rows.append({
            "number": number,
            "connection": name,
            "sourceKeys": keys,
            "status": status,
            "methodStatus": baseline,
            "note": note,
        })
    return rows


def plot_inventory(output: Path, sources: list[dict], connections: list[dict], generated_at: str) -> None:
    fig = plt.figure(figsize=(17, 12.5), facecolor="#f8fafc")
    ax = fig.add_axes([0.035, 0.05, 0.93, 0.88])
    ax.axis("off")
    ax.text(0, 1.04, "Inventario de fuentes para 17 conexiones pendientes/parciales", fontsize=20, weight="bold", transform=ax.transAxes)
    ax.text(0, 1.012, f"Verificacion automatica de endpoints exactos. Generado {generated_at}.", fontsize=10, color="#475569", transform=ax.transAxes)

    x_cols = [0.0, 0.045, 0.245, 0.345, 0.51]
    widths = [0.04, 0.19, 0.09, 0.15, 0.47]
    y = 0.962
    row_h = 0.030
    headers = ["N", "Conexion", "Estado", "Fuentes", "Lectura operativa"]
    for x, w, header in zip(x_cols, widths, headers):
        ax.add_patch(Rectangle((x, y), w, row_h, transform=ax.transAxes, facecolor="#e2e8f0", edgecolor="#cbd5e1"))
        ax.text(x + 0.006, y + row_h / 2, header, va="center", fontsize=9, weight="bold", transform=ax.transAxes)
    y -= row_h

    counts: dict[str, int] = {}
    for row in connections:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
        bg = "#ffffff" if row["number"] % 2 else "#f8fafc"
        for x, w in zip(x_cols, widths):
            ax.add_patch(Rectangle((x, y), w, row_h, transform=ax.transAxes, facecolor=bg, edgecolor="#e2e8f0", linewidth=0.6))
        color = STATUS_COLOR.get(row["status"], "#475569")
        ax.text(x_cols[0] + 0.006, y + row_h / 2, str(row["number"]), va="center", fontsize=8.1, transform=ax.transAxes)
        ax.text(x_cols[1] + 0.006, y + row_h / 2, row["connection"], va="center", fontsize=8.1, transform=ax.transAxes)
        ax.text(x_cols[2] + 0.006, y + row_h / 2, row["status"], va="center", fontsize=8.1, color=color, weight="bold", transform=ax.transAxes)
        ax.text(x_cols[3] + 0.006, y + row_h / 2, ", ".join(row["sourceKeys"]), va="center", fontsize=7.7, color="#334155", transform=ax.transAxes)
        ax.text(x_cols[4] + 0.006, y + row_h / 2, row["note"], va="center", fontsize=7.5, color="#334155", transform=ax.transAxes)
        y -= row_h

    y -= 0.028
    ax.text(0.0, y, "Fuentes verificadas o pendientes", fontsize=12, weight="bold", transform=ax.transAxes)
    ax.text(0.46, y, "Resumen", fontsize=12, weight="bold", transform=ax.transAxes)
    y -= row_h
    source_y = y
    for src in sources:
        color = STATUS_COLOR.get(src["status"], "#475569")
        date = src.get("latestDate", "")
        extra = f" | ultimo: {date}" if date else ""
        label = f"{src['key']}: {src['status']}{extra} - {src['label']}"
        ax.text(0.008, source_y, label, fontsize=8.2, color=color, transform=ax.transAxes)
        source_y -= 0.024

    summary_lines = [
        f"Operativo: {counts.get('operativo', 0)}",
        f"Parcial: {counts.get('parcial', 0)}",
        f"Pendiente: {counts.get('pendiente', 0)}",
        f"Error de acceso: {counts.get('error', 0)}",
        "",
        "Criterio: operativo = fuente y parser disponibles.",
        "Parcial = fuente accesible pero falta metodo/serie/rezago.",
        "Pendiente = falta endpoint exacto o fuente local.",
        "No se inventan datos ni se completan valores faltantes.",
    ]
    for idx, line in enumerate(summary_lines):
        ax.text(0.46, y - idx * 0.028, line, fontsize=9.3, color="#0f172a" if idx < 4 else "#475569", weight="bold" if idx < 4 else "normal", transform=ax.transAxes)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    generated_at = datetime.now(timezone.utc).isoformat()
    source_results = [verify_source(source, args.timeout) for source in SOURCES]
    source_lookup = {item["key"]: item for item in source_results}
    connection_rows = summarize_connections(source_lookup)

    output = Path(args.output).resolve()
    metadata_output = Path(args.metadata_output).resolve()
    plot_inventory(output, source_results, connection_rows, generated_at)

    counts: dict[str, int] = {}
    for row in connection_rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1

    payload = {
        "generatedAt": generated_at,
        "image": "/public/maps/teleconnection_source_inventory_latest.png",
        "connectionCount": len(connection_rows),
        "statusCounts": counts,
        "sources": source_results,
        "connections": connection_rows,
        "limitations": [
            "Este inventario verifica acceso y frescura basica; no reemplaza validacion estadistica ni revision bibliografica.",
            "Las conexiones con MJO/IOD/A-SAM/SACZ/bloqueos/hidrologia requieren metodologia especifica antes de usarse como diagnostico operacional.",
        ],
    }
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {output}")
    print(f"Saved {metadata_output}")


if __name__ == "__main__":
    main()
