#!/usr/bin/env python3
"""Convert meteorological run outputs into the web dashboard latest.json."""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_DB = PROJECT_ROOT / "database" / "vp200_local.sqlite"


STAT_LABELS = {
    "Anomalia media (10^6 m2 s-1)": ("Anomalia media", "10^6 m2 s-1"),
    "Minimo (10^6 m2 s-1)": ("Minimo", "10^6 m2 s-1"),
    "Maximo (10^6 m2 s-1)": ("Maximo", "10^6 m2 s-1"),
    "P10 (10^6 m2 s-1)": ("Percentil 10", "10^6 m2 s-1"),
    "P90 (10^6 m2 s-1)": ("Percentil 90", "10^6 m2 s-1"),
    "% territorio positivo": ("Territorio positivo", "%"),
    "% territorio negativo": ("Territorio negativo", "%"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Publish VP200 run outputs to public/data/latest.json")
    parser.add_argument("--run-workdir", required=True, help="Directory created by velocity_potential_anomaly_argentina.py")
    parser.add_argument("--site-root", default=".", help="Site project root")
    return parser.parse_args()


def read_json(path: Path, fallback):
    if not path.exists():
        return fallback
    return json.loads(path.read_text(encoding="utf-8"))


def split_valid_period(value: str | None) -> tuple[str | None, str | None]:
    if not value:
        return None, None
    if " a " in value:
        start, end = value.split(" a ", 1)
        return start.strip(), end.strip()
    return value, value


def copy_if_exists(src: Path, dst: Path) -> str | None:
    if not src.exists():
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return "/" + str(dst.relative_to(dst.parents[1])).replace("\\", "/")


def init_local_database(db_path: Path = LOCAL_DB) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS argentina_daily_stats (
            valid_date TEXT PRIMARY KEY,
            generated_at TEXT NOT NULL,
            initialization TEXT,
            valid_start TEXT,
            valid_end TEXT,
            aggregation TEXT,
            source TEXT,
            mean REAL,
            minimum REAL,
            maximum REAL,
            p10 REAL,
            p90 REAL,
            positive_area REAL,
            negative_area REAL,
            context_map TEXT,
            argentina_map TEXT,
            metadata_json TEXT NOT NULL,
            stats_json TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def save_daily_stats(
    conn: sqlite3.Connection,
    generated_at: str,
    metadata: dict,
    stat_lookup: dict,
    context_map: str | None,
    argentina_map: str | None,
) -> None:
    valid_date = (metadata.get("target_start_utc") or generated_at)[:10]
    conn.execute(
        """
        INSERT INTO argentina_daily_stats (
            valid_date, generated_at, initialization, valid_start, valid_end,
            aggregation, source, mean, minimum, maximum, p10, p90,
            positive_area, negative_area, context_map, argentina_map,
            metadata_json, stats_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(valid_date) DO UPDATE SET
            generated_at = excluded.generated_at,
            initialization = excluded.initialization,
            valid_start = excluded.valid_start,
            valid_end = excluded.valid_end,
            aggregation = excluded.aggregation,
            source = excluded.source,
            mean = excluded.mean,
            minimum = excluded.minimum,
            maximum = excluded.maximum,
            p10 = excluded.p10,
            p90 = excluded.p90,
            positive_area = excluded.positive_area,
            negative_area = excluded.negative_area,
            context_map = excluded.context_map,
            argentina_map = excluded.argentina_map,
            metadata_json = excluded.metadata_json,
            stats_json = excluded.stats_json
        """,
        (
            valid_date,
            generated_at,
            metadata.get("init_utc"),
            metadata.get("target_start_utc"),
            metadata.get("target_end_utc"),
            metadata.get("aggregation", "custom"),
            metadata.get("forecast_source", "ECMWF/Copernicus"),
            stat_lookup.get("Anomalia media (10^6 m2 s-1)"),
            stat_lookup.get("Minimo (10^6 m2 s-1)"),
            stat_lookup.get("Maximo (10^6 m2 s-1)"),
            stat_lookup.get("P10 (10^6 m2 s-1)"),
            stat_lookup.get("P90 (10^6 m2 s-1)"),
            stat_lookup.get("% territorio positivo"),
            stat_lookup.get("% territorio negativo"),
            context_map,
            argentina_map,
            json.dumps(metadata, ensure_ascii=False, sort_keys=True),
            json.dumps(stat_lookup, ensure_ascii=False, sort_keys=True),
        ),
    )
    conn.commit()


def read_history(conn: sqlite3.Connection, limit: int = 14) -> list[dict]:
    rows = conn.execute(
        """
        SELECT valid_date, mean, positive_area, negative_area
        FROM argentina_daily_stats
        ORDER BY valid_date DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [
        {
            "date": row[0],
            "mean": row[1],
            "positiveArea": row[2],
            "negativeArea": row[3],
        }
        for row in rows
    ]


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_workdir).resolve()
    site_root = Path(args.site_root).resolve()
    public_dir = site_root / "public"
    latest_path = public_dir / "data" / "latest.json"

    metadata = read_json(run_dir / "metadata.json", {})
    stats_path = run_dir / "argentina_velocity_potential_anomaly_stats.csv"

    metrics = []
    stat_lookup = {}
    stats_available = stats_path.exists()
    if stats_available:
        stats = pd.read_csv(stats_path)
        for _, row in stats.iterrows():
            label = str(row["Indicador"])
            value = round(float(row["Resultado"]), 2)
            display_label, unit = STAT_LABELS.get(label, (label, ""))
            metrics.append({"label": display_label, "value": value, "unit": unit})
            stat_lookup[label] = value
    else:
        print(f"WARNING: no se encontraron estadisticas VP200 en {stats_path}. Se actualiza el indice de mapas solamente.")
        for display_label, unit in [
            ("Anomalia media", "10^6 m2 s-1"),
            ("Minimo", "10^6 m2 s-1"),
            ("Maximo", "10^6 m2 s-1"),
            ("Territorio positivo", "%"),
            ("Territorio negativo", "%"),
        ]:
            metrics.append({"label": display_label, "value": None, "unit": unit})

    date_token = datetime.now(timezone.utc).strftime("%Y%m%d")
    context_map = copy_if_exists(
        run_dir / "velocity_potential_anomaly_200hPa_south_america_context.png",
        public_dir / "maps" / f"vp200_context_{date_token}.png",
    )
    argentina_map = copy_if_exists(
        run_dir / "velocity_potential_anomaly_200hPa_argentina.png",
        public_dir / "maps" / f"vp200_argentina_{date_token}.png",
    )
    south_america_map = "/public/maps/vp200_south_america_latest.png" if (public_dir / "maps" / "vp200_south_america_latest.png").exists() else context_map
    argentina_focus_map = "/public/maps/vp200_argentina_latest.png" if (public_dir / "maps" / "vp200_argentina_latest.png").exists() else argentina_map
    moisture_transport_map = "/public/maps/moisture_transport_latest.png" if (public_dir / "maps" / "moisture_transport_latest.png").exists() else None
    moisture_transport_animation = "/public/maps/moisture_transport_3days_latest.gif" if (public_dir / "maps" / "moisture_transport_3days_latest.gif").exists() else None
    teleconnections_map = "/public/maps/teleconnections_enso_sam_latest.png" if (public_dir / "maps" / "teleconnections_enso_sam_latest.png").exists() else None
    ar_sallj_map = "/public/maps/ar_sallj_diagnostic_latest.png" if (public_dir / "maps" / "ar_sallj_diagnostic_latest.png").exists() else None
    sallj_sacz_map = "/public/maps/sallj_sacz_diagnostic_latest.png" if (public_dir / "maps" / "sallj_sacz_diagnostic_latest.png").exists() else None
    compound_risk_map = "/public/maps/compound_risk_matrix_latest.png" if (public_dir / "maps" / "compound_risk_matrix_latest.png").exists() else None
    advanced_network_map = "/public/maps/advanced_teleconnection_network_latest.png" if (public_dir / "maps" / "advanced_teleconnection_network_latest.png").exists() else None
    advanced_coverage_map = "/public/maps/advanced_module_coverage_latest.png" if (public_dir / "maps" / "advanced_module_coverage_latest.png").exists() else None
    teleconnection_source_inventory_map = "/public/maps/teleconnection_source_inventory_latest.png" if (public_dir / "maps" / "teleconnection_source_inventory_latest.png").exists() else None
    jet_stream_map = "/public/maps/jet_stream_300hpa_latest.png" if (public_dir / "maps" / "jet_stream_300hpa_latest.png").exists() else None
    jet_stream_nea_map = "/public/maps/jet_stream_300hpa_nea_latest.png" if (public_dir / "maps" / "jet_stream_300hpa_nea_latest.png").exists() else None
    jet_stream_animation = "/public/maps/jet_stream_300hpa_3days_latest.gif" if (public_dir / "maps" / "jet_stream_300hpa_3days_latest.gif").exists() else None
    tcw_south_america_map = "/public/maps/tcw_south_america_pacific_nino34_latest.png" if (public_dir / "maps" / "tcw_south_america_pacific_nino34_latest.png").exists() else None
    tcw_nea_argentina_map = "/public/maps/tcw_nea_argentina_latest.png" if (public_dir / "maps" / "tcw_nea_argentina_latest.png").exists() else None
    tcw_nea_isohyets_map = "/public/maps/tcw_nea_isohyets_latest.png" if (public_dir / "maps" / "tcw_nea_isohyets_latest.png").exists() else None
    south_america_metadata = read_json(public_dir / "maps" / "vp200_south_america_latest.json", {})
    jet_metadata = read_json(public_dir / "data" / "jet_stream_300hpa_latest.json", {})
    fallback_valid_start, fallback_valid_end = split_valid_period(south_america_metadata.get("valid"))
    fallback_source = south_america_metadata.get("source") or "ECMWF Open Data"
    if jet_metadata:
        fallback_source = f"{fallback_source} / NOAA GFS"

    generated_at = datetime.now(timezone.utc).isoformat()
    conn = init_local_database()
    if stats_available:
        save_daily_stats(conn, generated_at, metadata, stat_lookup, context_map, argentina_map)
    history = read_history(conn)
    conn.close()

    mean = stat_lookup.get("Anomalia media (10^6 m2 s-1)")
    sign_text = "positiva" if mean is not None and mean > 0 else "negativa" if mean is not None and mean < 0 else "cercana a cero"

    latest = {
        "generatedAt": generated_at,
        "status": "ready" if stats_available else "partial",
        "source": metadata.get("forecast_source") or fallback_source,
        "initialization": metadata.get("init_utc") or south_america_metadata.get("init"),
        "validPeriod": {
            "start": metadata.get("target_start_utc") or fallback_valid_start,
            "end": metadata.get("target_end_utc") or fallback_valid_end,
            "aggregation": metadata.get("aggregation", "custom"),
        },
        "maps": {
            "context": context_map,
            "southAmerica": south_america_map,
            "argentinaFocus": argentina_focus_map,
            "tcwSouthAmerica": tcw_south_america_map,
            "tcwNeaArgentina": tcw_nea_argentina_map,
            "tcwNeaIsohyets": tcw_nea_isohyets_map,
            "moistureTransport": moisture_transport_map,
            "moistureTransportAnimation": moisture_transport_animation,
            "teleconnectionsEnsoSam": teleconnections_map,
            "arSalljDiagnostic": ar_sallj_map,
            "salljSaczDiagnostic": sallj_sacz_map,
            "compoundRiskMatrix": compound_risk_map,
            "advancedTeleconnectionNetwork": advanced_network_map,
            "advancedModuleCoverage": advanced_coverage_map,
            "teleconnectionSourceInventory": teleconnection_source_inventory_map,
            "jetStream300": jet_stream_map,
            "jetStream300Nea": jet_stream_nea_map,
            "jetStream300Animation": jet_stream_animation,
            "argentina": argentina_map,
        },
        "argentina": {
            "summary": (
                f"La anomalia media territorial sobre Argentina es {sign_text}. Revisar el mapa regional para ubicar maximos, minimos y gradientes."
                if stats_available
                else "Los mapas disponibles fueron actualizados. Las metricas VP200 quedan pendientes hasta contar con climatologia ERA5/CDS local o credenciales CDS."
            ),
            "metrics": metrics,
        },
        # Auditoria 2026-11-17: sin estadisticas ERA5 el mapa es chi total pronosticado, no anomalia.
        "interpretation": ([
            "Valores negativos de chi en 200 hPa suelen indicar divergencia anomalamente reforzada en altura, compatible con conveccion tropical/subtropical favorecida si otras variables acompanan.",
            "Valores positivos de chi suelen indicar convergencia anomalamente reforzada en altura, compatible con conveccion relativamente suprimida.",
        ] if stats_available else [
            "Los mapas actuales muestran chi total pronosticado en 200 hPa, no su anomalia: valores negativos indican divergencia en altura y positivos convergencia, sin compararlos con la climatologia.",
            "Sin climatologia ERA5 no puede afirmarse que la divergencia o convergencia sea anomala para la fecha.",
        ]) + [
            "La lectura operativa debe contrastarse con precipitacion prevista, OLR, humedad, viento en capas bajas y forzantes regionales antes de inferir impactos locales.",
        ],
        "limitations": [
            "La anomalia publicada depende de la climatologia y del sistema de pronostico seleccionado.",
            "Para productos estacionales, la comparacion contra hindcasts del mismo sistema es metodologicamente preferible a ERA5 cuando esten disponibles.",
            "El tablero muestra VP200; no reemplaza un pronostico hidrometeorologico integral.",
        ],
        "history": history,
    }

    latest_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path.write_text(json.dumps(latest, indent=2), encoding="utf-8")
    print(f"Updated {latest_path}")
    print(f"Updated local database: {LOCAL_DB}")


if __name__ == "__main__":
    main()
