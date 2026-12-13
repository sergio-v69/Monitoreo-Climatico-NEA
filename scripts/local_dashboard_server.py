#!/usr/bin/env python3
"""Local dashboard server with an update endpoint for VP200 Argentina."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import threading
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[1]
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8766
STATE_LOCK = threading.Lock()
STATE = {
    "running": False,
    "startedAt": None,
    "finishedAt": None,
    "returnCode": None,
    "logFile": None,
    "message": "Sin corrida activa.",
}
LOCAL_DB = ROOT / "database" / "vp200_local.sqlite"
SOUTH_AMERICA_METADATA = ROOT / "public" / "maps" / "vp200_south_america_latest.json"
STEPS_STATUS = ROOT / "work" / "ultima_corrida" / "estado_pasos.json"


def read_steps_status() -> dict | None:
    """Estado por paso escrito por actualizar_diario.ps1 (auditoria 2026-11-17)."""
    try:
        return json.loads(STEPS_STATUS.read_text(encoding="utf-8-sig"))
    except Exception:
        return None


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def latest_log(since_iso: str | None = None) -> str | None:
    logs = sorted((ROOT / "logs").glob("actualizacion_*.log"), key=lambda item: item.stat().st_mtime)
    if since_iso:
        # Auditoria 2026-11-17: no asociar a esta corrida un log de una corrida anterior.
        since = datetime.fromisoformat(since_iso).timestamp() - 5
        logs = [item for item in logs if item.stat().st_mtime >= since]
    if not logs:
        return None
    return str(logs[-1].relative_to(ROOT)).replace("\\", "/")


def summarize_log(log_file: str | None) -> str:
    if not log_file:
        return "La actualizacion termino con error. Revisa el log."
    path = ROOT / log_file
    if not path.exists():
        return "La actualizacion termino con error. Revisa el log."
    text = path.read_text(encoding="utf-8", errors="ignore")
    if "Faltan credenciales CDS" in text:
        return f"Faltan credenciales CDS para descargar ERA5. Configura {Path.home() / '.cdsapirc'}."
    for line in reversed(text.splitlines()):
        clean = line.strip()
        if clean.startswith("RuntimeError:"):
            return clean.replace("RuntimeError:", "").strip()
        if "Faltan credenciales CDS" in clean:
            return clean
    return "La actualizacion termino con error. Revisa el log."


def south_america_generated_after(started_at: str | None) -> bool:
    if not started_at or not SOUTH_AMERICA_METADATA.exists():
        return False
    try:
        started = datetime.fromisoformat(started_at)
        meta = json.loads(SOUTH_AMERICA_METADATA.read_text(encoding="utf-8"))
        generated_at = meta.get("generatedAt")
        if not generated_at:
            return False
        return datetime.fromisoformat(generated_at) >= started
    except Exception:
        return False


def set_state(**updates) -> None:
    with STATE_LOCK:
        STATE.update(updates)


def snapshot_state() -> dict:
    with STATE_LOCK:
        return dict(STATE)


def database_status() -> dict:
    if not LOCAL_DB.exists():
        return {
            "exists": False,
            "path": str(LOCAL_DB.relative_to(ROOT)).replace("\\", "/"),
            "historicalFiles": 0,
            "readyHistoricalFiles": 0,
            "dailyStats": 0,
        }
    conn = sqlite3.connect(LOCAL_DB)
    try:
        historical = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='historical_era5_files'"
        ).fetchone()[0]
        daily = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='argentina_daily_stats'"
        ).fetchone()[0]
        historical_files = (
            conn.execute("SELECT COUNT(*) FROM historical_era5_files").fetchone()[0] if historical else 0
        )
        ready_historical_files = (
            conn.execute("SELECT COUNT(*) FROM historical_era5_files WHERE status = 'ready'").fetchone()[0]
            if historical
            else 0
        )
        daily_stats = conn.execute("SELECT COUNT(*) FROM argentina_daily_stats").fetchone()[0] if daily else 0
        return {
            "exists": True,
            "path": str(LOCAL_DB.relative_to(ROOT)).replace("\\", "/"),
            "historicalFiles": historical_files,
            "readyHistoricalFiles": ready_historical_files,
            "dailyStats": daily_stats,
        }
    finally:
        conn.close()


def run_update() -> None:
    # El estado "running" ya fue fijado de forma atomica en do_POST.
    started_at = snapshot_state().get("startedAt")
    command = [
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(ROOT / "actualizar_diario.ps1"),
        "-OpenDataSource",
        "google",
        "-Deterministic",
    ]
    try:
        proc = subprocess.run(command, cwd=ROOT)
        log_file = latest_log(started_at)
        steps = read_steps_status()
        if proc.returncode == 0:
            message = "Actualizacion finalizada."
            pending = [k for k, v in (steps or {}).get("pasos", {}).items() if str(v).startswith("omitido")]
            if pending:
                message += " Pendiente: " + ", ".join(pending) + "."
        elif proc.returncode == 2:
            failed = (steps or {}).get("pasos_fallidos") or []
            message = "Actualizacion PARCIAL. Pasos con error: " + (", ".join(failed) if failed else "ver log") + ". Los demas productos se actualizaron."
        elif proc.returncode == 3:
            message = "Ya hay una actualizacion en curso (por ejemplo, la tarea programada). Espera a que termine y vuelve a intentar."
        else:
            message = summarize_log(log_file)
        if proc.returncode not in (0, 2, 3) and south_america_generated_after(snapshot_state().get("startedAt")):
            message = f"Mapa de Sudamerica actualizado. {message}"
        set_state(
            running=False,
            finishedAt=now_iso(),
            returnCode=proc.returncode,
            logFile=log_file,
            message=message,
            steps=steps,
        )
    except Exception as exc:
        set_state(
            running=False,
            finishedAt=now_iso(),
            returnCode=-1,
            logFile=latest_log(started_at),
            message=f"No se pudo ejecutar la actualizacion: {exc}",
        )


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def send_json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/run-status":
            self.send_json(snapshot_state())
            return
        if path == "/api/db-status":
            self.send_json(database_status())
            return
        super().do_GET()

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/run-update":
            self.send_error(404)
            return
        # Auditoria 2026-11-17: comprobar y marcar "running" bajo el mismo lock evita dos corridas simultaneas.
        with STATE_LOCK:
            if STATE["running"]:
                self.send_json(dict(STATE), status=409)
                return
            STATE.update(
                running=True,
                startedAt=now_iso(),
                finishedAt=None,
                returnCode=None,
                logFile=None,
                steps=None,
                message="Actualizacion en curso. Esto puede tardar varios minutos.",
            )
        thread = threading.Thread(target=run_update, daemon=True)
        thread.start()
        self.send_json(snapshot_state(), status=202)


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"VP200 Argentina local server: http://localhost:{PORT}/local/vp200_argentina_diario.html")
    server.serve_forever()


if __name__ == "__main__":
    main()
