#!/usr/bin/env python3
"""Orquestador comun del tablero Monitoreo Climatico NEA (VP200 Argentina).

Lo usan las dos versiones:
  * PC (Windows): actualizar_diario.ps1 prepara el entorno y llama a este script.
  * GitHub Actions (Linux): el workflow .github/workflows/actualizar.yml lo llama directamente.

Ejecuta los mismos pasos, con los mismos argumentos, que antes tenia actualizar_diario.ps1.
Un paso fallido no detiene a los demas: los scripts conservan el producto anterior.

Codigos de salida:
  0 = completo, 2 = parcial (algun paso fallo), 3 = ya hay una corrida en curso,
  1 = fallo la publicacion (update_daily_data.py).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--forecast-source", default="opendata")
    p.add_argument("--init-utc", default="")
    p.add_argument("--target-start", default="")
    p.add_argument("--target-end", default="")
    p.add_argument("--aggregation", default="custom")
    p.add_argument("--opendata-source", default="google")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--allow-fallback-solver", action="store_true")
    p.add_argument("--lock", action="store_true", help="Tomar bloqueo exclusivo work/actualizacion.lock (no hace falta si lo toma el .ps1).")
    p.add_argument("--environment", default="local", choices=["local", "github"], help="Solo se registra en el estado de la corrida.")
    return p.parse_args()


def acquire_lock():
    path = ROOT / "work" / "actualizacion.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+")
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"Ya hay una actualizacion en curso (bloqueo: {path}). Se cancela esta ejecucion.")
        sys.exit(3)
    return handle


class Runner:
    def __init__(self, log_file: Path):
        self.log_file = log_file
        self.codes: dict[str, int | None] = {}

    def log(self, text: str) -> None:
        print(text, flush=True)
        with self.log_file.open("a", encoding="utf-8") as fh:
            fh.write(text + "\n")

    def run(self, key: str, args: list[str], warning: str) -> int:
        self.log(f"\n=== {key}: {' '.join(args)}")
        with self.log_file.open("a", encoding="utf-8") as fh:
            proc = subprocess.Popen(
                [PY, *args],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                fh.write(line)
            code = proc.wait()
        self.codes[key] = code
        if code != 0:
            self.log(f"ADVERTENCIA: {warning} (codigo {code}). Revisa el log: {self.log_file.name}")
        return code


def has_cds_credentials() -> bool:
    if os.environ.get("CDSAPI_URL") and os.environ.get("CDSAPI_KEY"):
        return True
    rc = Path.home() / ".cdsapirc"
    if not rc.exists():
        return False
    text = rc.read_text(encoding="utf-8", errors="ignore")
    import re

    return bool(re.search(r"(?m)^\s*url\s*:", text) and re.search(r"(?m)^\s*key\s*:", text))


def latest_netcdf() -> Path | None:
    candidates = []
    for base in ("work", "data", "public/data"):
        folder = ROOT / base
        if folder.exists():
            candidates += [f for f in folder.rglob("*") if f.suffix in (".nc", ".netcdf") and ".venv" not in f.parts and f.is_file()]
    return max(candidates, key=lambda f: f.stat().st_mtime) if candidates else None


def step_status(code: int | None) -> str:
    if code is None:
        return "no ejecutado"
    return "ok" if code == 0 else f"error (codigo {code})"


def main() -> int:
    a = parse_args()
    os.chdir(ROOT)
    lock = acquire_lock() if a.lock else None  # noqa: F841 (se libera al terminar el proceso)

    now = datetime.now(timezone.utc)
    init_utc = a.init_utc or (now - timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z")
    target_start = a.target_start or (now + timedelta(days=1)).strftime("%Y-%m-%d")
    target_end = a.target_end or (now + timedelta(days=7)).strftime("%Y-%m-%d")

    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "work" / "matplotlib"))
    os.environ.setdefault("XDG_DATA_HOME", str(ROOT / "work" / "xdg"))
    os.environ["TQDM_DISABLE"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    # Logo flotante de la Municipalidad en todas las figuras (scripts/_hooks/sitecustomize.py).
    hooks = str(ROOT / "scripts" / "_hooks")
    os.environ["PYTHONPATH"] = os.pathsep.join([hooks, *[x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x and x != hooks]])
    for d in (os.environ["MPLCONFIGDIR"], os.environ["XDG_DATA_HOME"], ROOT / "logs", ROOT / "work" / "ultima_corrida"):
        Path(d).mkdir(parents=True, exist_ok=True)

    log_file = ROOT / "logs" / f"actualizacion_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    r = Runner(log_file)
    r.log(f"Inicio {now.strftime('%Y-%m-%dT%H:%M:%SZ')} | entorno={a.environment} | init={init_utc}")

    od = ["--opendata-source", a.opendata_source]
    grib_q = str(Path("work") / "moisture_transport_latest" / "ecmwf_open_data_q_uv_pressure_levels.grib2")

    r.run("pronostico_resistencia", ["scripts/update_resistencia_forecast.py"],
          "No se pudo actualizar el pronostico de Resistencia")
    r.run("vp200_sudamerica", ["scripts/generate_south_america_context_map.py", "--download-latest", *od, "--init", init_utc],
          "No se pudo regenerar public/maps/vp200_south_america_latest.png")

    context_grib = ROOT / "work" / "south_america_context_latest" / "ecmwf_open_data_200hpa_uv.grib2"
    arg_map = ["scripts/generate_argentina_focus_map.py"]
    if context_grib.exists():
        arg_map += ["--source-file", str(context_grib)]
    r.run("vp200_argentina", arg_map, "No se pudo regenerar public/maps/vp200_argentina_latest.png")

    r.run("transporte_humedad", ["scripts/generate_moisture_transport_map.py", "--download-latest", *od, "--init", init_utc],
          "No se pudo regenerar public/maps/moisture_transport_latest.png")
    r.run("animacion_humedad", ["scripts/generate_moisture_transport_animation.py", "--download-missing", *od, "--init", init_utc],
          "No se pudo regenerar public/maps/moisture_transport_3days_latest.gif")
    r.run("teleconexiones_enos_sam_ar", ["scripts/generate_teleconnection_ar_monitor.py", "--source-file", grib_q],
          "No se pudo regenerar el monitor ENOS/SAM/AR")
    r.run("sallj_sacz", ["scripts/generate_sallj_sacz_diagnostic.py", "--source-file", grib_q],
          "No se pudo regenerar el diagnostico SALLJ-SACZ")
    r.run("auditoria_teleconexiones", ["scripts/generate_advanced_climate_network_audit.py"],
          "No se pudo regenerar la auditoria avanzada de teleconexiones")
    r.run("inventario_fuentes", ["scripts/generate_teleconnection_source_inventory.py"],
          "No se pudo regenerar el inventario de fuentes de teleconexiones")
    # Modulo ENOS/IOD/MJO/SAM/SIS: un indice fallido no bloquea el resto del tablero.
    r.run("modulo_teleconexiones", ["scripts/generate_climate_variability_module.py"],
          "No se pudo generar el modulo de teleconexiones y variabilidad climatica")
    # Modulo origen de humedad, trayectorias y frentes hacia Resistencia.
    r.run("modulo_humedad_resistencia", ["scripts/generate_moisture_origin_module.py"],
          "No se pudo generar el modulo de origen de humedad y frentes")
    # Animacion rios atmosfericos y SALLJ: -72 h (analisis) a +72 h (pronostico), reutiliza la cache GFS anterior.
    r.run("animacion_ar_sallj", ["scripts/generate_ar_sallj_animation.py"],
          "No se pudo generar la animacion de rios atmosfericos y SALLJ")
    r.run("jet_300hpa", ["scripts/generate_jet_stream_300hpa.py",
                         "--output", "public/maps/jet_stream_300hpa_latest.png",
                         "--metadata-output", "public/data/jet_stream_300hpa_latest.json",
                         "--workdir", "work/jet_stream", "--forecast-hour", "6", "--level", "300",
                         "--units", "kmh", "--init", "latest"],
          "No se pudo regenerar public/maps/jet_stream_300hpa_latest.png")
    r.run("animacion_jet_300hpa", ["scripts/generate_jet_stream_300hpa_animation.py",
                                   "--output", "public/maps/jet_stream_300hpa_3days_latest.gif",
                                   "--metadata-output", "public/data/jet_stream_300hpa_3days_latest.json",
                                   "--workdir", "work/jet_stream", "--start-forecast-hour", "0",
                                   "--end-forecast-hour", "72", "--step-hours", "3", "--level", "300",
                                   "--units", "kmh", "--init", "latest"],
          "No se pudo regenerar public/maps/jet_stream_300hpa_3days_latest.gif")

    nc = latest_netcdf()
    if nc:
        tcw_src = [str(nc)]
    else:
        r.log("No se encontro NetCDF ERA5 TCW. Se genera respaldo TCW pronosticado con ECMWF Open Data.")
        tcw_src = ["--download-latest", *od, "--init", init_utc]
    r.run("tcw_sudamerica", ["scripts/generate_tcw_south_america_map.py", *tcw_src],
          "No se pudo regenerar public/maps/tcw_south_america_pacific_nino34_latest.png")
    r.run("tcw_nea", ["scripts/generate_tcw_nea_argentina_map.py", *tcw_src],
          "No se pudo regenerar public/maps/tcw_nea_argentina_latest.png")
    r.run("tcw_nea_isolineas", ["scripts/generate_tcw_nea_isohyets_map.py", *tcw_src],
          "No se pudo regenerar public/maps/tcw_nea_isohyets_latest.png")

    vp200_status = "omitido (sin credenciales CDS)"
    if has_cds_credentials():
        vp200 = ["scripts/velocity_potential_anomaly_argentina.py",
                 "--forecast-source", a.forecast_source, "--init", init_utc,
                 "--target-start", target_start, "--target-end", target_end,
                 "--aggregation", a.aggregation, "--opendata-source", a.opendata_source,
                 "--workdir", str(Path("work") / "ultima_corrida")]
        if a.deterministic:
            vp200.append("--deterministic")
        if a.allow_fallback_solver:
            vp200.append("--allow-fallback-solver")
        r.run("anomalia_vp200_era5", vp200,
              "El calculo estadistico VP200 fallo. Se publican los mapas disponibles y las metricas quedan pendientes")
        vp200_status = None
    else:
        r.log("No se encontraron credenciales CDS/ERA5. Se omite la anomalia completa VP200 y se publican los mapas pronosticados disponibles.")

    publish = r.run("publicacion", ["scripts/update_daily_data.py", "--run-workdir", str(Path("work") / "ultima_corrida"), "--site-root", "."],
                    "La publicacion del tablero fallo")

    order = ["pronostico_resistencia", "vp200_sudamerica", "vp200_argentina", "transporte_humedad", "animacion_humedad",
             "teleconexiones_enos_sam_ar", "sallj_sacz", "auditoria_teleconexiones", "inventario_fuentes",
             "modulo_teleconexiones", "modulo_humedad_resistencia", "animacion_ar_sallj", "jet_300hpa", "animacion_jet_300hpa",
             "tcw_sudamerica", "tcw_nea", "tcw_nea_isolineas", "anomalia_vp200_era5", "publicacion"]
    steps = OrderedDict()
    for key in order:
        steps[key] = vp200_status if (key == "anomalia_vp200_era5" and vp200_status) else step_status(r.codes.get(key))
    failed = [k for k, v in steps.items() if v.startswith("error")]
    report = OrderedDict(
        finalizado_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        entorno=a.environment,
        log="logs/" + log_file.name,
        resultado="parcial" if failed else "completo",
        pasos_fallidos=failed,
        pasos=steps,
    )
    text = json.dumps(report, ensure_ascii=False, indent=2)
    (ROOT / "work" / "ultima_corrida" / "estado_pasos.json").write_text(text, encoding="utf-8")
    # Copia publica para el modo nube del tablero (GitHub Pages).
    (ROOT / "public" / "data").mkdir(parents=True, exist_ok=True)
    (ROOT / "public" / "data" / "estado_corrida.json").write_text(text, encoding="utf-8")
    r.log("Estado por paso: " + "; ".join(f"{k}={v}" for k, v in steps.items()))

    if publish != 0:
        r.log("La publicacion del tablero fallo.")
        return 1
    if failed:
        r.log("\nActualizacion PARCIAL. Pasos con error: " + ", ".join(failed))
        return 2
    r.log("\nActualizacion finalizada.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
