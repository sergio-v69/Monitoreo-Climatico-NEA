"""Lluvia observada en Resistencia para los paneles de los graficos IOD, MJO, SAM y SIS.

Serie principal: registro mensual de la Subsecretaria de Asuntos Hidricos (data/Registro_Anual_de_
Precipitaciones_SSAH.xlsx, una hoja por anio con "REGISTRO AAAA" y los meses con su total en mm).
Para actualizarla alcanza con reemplazar ese archivo.

Contraste y meses sin registro: estacion SMN Resistencia Aero (OMM 87155).
  1. Totales mensuales que el SMN informa a la OMM (mensajes CLIMAT), publicados por la JMA (ClimatView),
     con la normal 1991-2020. Es la fuente oficial mensual; llega con unas semanas de demora.
  2. Bases diarias de la NOAA (GHCN-Daily, GSOD), que suman los mensajes sinopticos del SMN. Un mes se usa
     solo si tiene al menos MIN_COVERAGE de sus dias reportados.
"""
from __future__ import annotations

import calendar
import io
import json
import re
import unicodedata
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
XLSX = ROOT / "data" / "Registro_Anual_de_Precipitaciones_SSAH.xlsx"
GHCN_IDS = ("ARM00087155", "AR000087155")
GHCN_URL = "https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access/{sid}.csv"
GSOD_URL = "https://www.ncei.noaa.gov/data/global-summary-of-the-day/access/{year}/87155099999.csv"
JMA_URL = "https://www.data.jma.go.jp/cpd/monitor/climatview/graph_mkhtml.php?m={m}&n=87155&y={y}"
MIN_COVERAGE = 0.9
UA = {"User-Agent": "VP200-Monitoreo-NEA/1.0 (tablero municipal; contacto: Subsecretaria de Asuntos Hidricos)"}
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre",
         "octubre", "noviembre", "diciembre"]


def _norm(text: str) -> str:
    t = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", t).strip()


def load_ssah(path: Path = XLSX) -> pd.DataFrame:
    """Totales mensuales del registro SSAH: columnas year, month, mm."""
    import openpyxl

    if not path.exists():
        return pd.DataFrame(columns=["year", "month", "mm"])
    wb = openpyxl.load_workbook(path, data_only=True)
    rows = []
    for ws in wb.worksheets:
        year = None
        for r in ws.iter_rows(values_only=True):
            for v in r:
                m = re.search(r"registro\s+(\d{4})", _norm(v)) if v is not None else None
                if m:
                    year = int(m.group(1))
        if year is None:
            m = re.search(r"(\d{4})", ws.title)
            year = int(m.group(1)) if m else None
        if year is None:
            continue
        for r in ws.iter_rows(values_only=True):
            cells = list(r)
            for i, v in enumerate(cells):
                if v is None or _norm(v) not in MESES:
                    continue
                val = next((c for c in cells[i + 1:] if isinstance(c, (int, float))), None)
                if val is not None:
                    rows.append({"year": year, "month": MESES.index(_norm(v)) + 1, "mm": float(val)})
    df = pd.DataFrame(rows, columns=["year", "month", "mm"]).drop_duplicates(["year", "month"], keep="last")
    return df.sort_values(["year", "month"]).reset_index(drop=True)


def _get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_ghcn(cache: Path) -> tuple[pd.DataFrame | None, str]:
    """Lluvia diaria (mm) de Resistencia Aero en GHCN-Daily."""
    for sid in GHCN_IDS:
        try:
            raw = _get(GHCN_URL.format(sid=sid), timeout=120)
            df = pd.read_csv(io.BytesIO(raw), usecols=lambda c: c in ("DATE", "PRCP"), low_memory=False)
            if "PRCP" not in df.columns:
                continue
            df["date"] = pd.to_datetime(df["DATE"])
            df["mm"] = pd.to_numeric(df["PRCP"], errors="coerce") / 10.0   # decimos de mm
            df = df.dropna(subset=["mm"])[["date", "mm"]]
            df = df[df["date"] >= pd.Timestamp("2020-01-01")]
            if df.empty:
                continue
            cache.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(cache, index=False)
            return df, f"NOAA GHCN-Daily {sid}"
        except Exception as exc:
            print(f"Lluvia: GHCN-Daily {sid} no disponible ({exc})")
    if cache.exists():
        df = pd.read_csv(cache, parse_dates=["date"])
        return df, "NOAA GHCN-Daily (cache)"
    return None, "GHCN-Daily no disponible"


def fetch_gsod(years: list[int], cache_dir: Path) -> tuple[pd.DataFrame | None, str]:
    """Lluvia diaria (mm) de Resistencia Aero en GSOD (pulgadas, 99.99 = sin dato)."""
    frames = []
    for y in years:
        cache = cache_dir / f"gsod_87155_{y}.csv"
        try:
            raw = _get(GSOD_URL.format(year=y))
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(raw)
        except Exception as exc:
            print(f"Lluvia: GSOD {y} no disponible ({exc})")
            if not cache.exists():
                continue
            raw = cache.read_bytes()
        df = pd.read_csv(io.BytesIO(raw), low_memory=False)
        if "PRCP" not in df.columns:
            continue
        df["date"] = pd.to_datetime(df["DATE"])
        p = pd.to_numeric(df["PRCP"], errors="coerce")
        df["mm"] = p.where(p < 99.0) * 25.4
        frames.append(df.dropna(subset=["mm"])[["date", "mm"]])
    if not frames:
        return None, "GSOD no disponible"
    return pd.concat(frames).drop_duplicates("date").sort_values("date"), "NOAA GSOD 87155"


def fetch_jma(today: date, months_back: int = 40, cache: Path | None = None) -> tuple[pd.DataFrame | None, str]:
    """Totales mensuales CLIMAT del SMN (via JMA ClimatView): year, month, mm, normal."""
    rows = {}
    end = (pd.Timestamp(today.year, today.month, 1) - pd.offsets.MonthBegin(1))
    pages = [end, end - pd.offsets.MonthBegin(24)] if months_back > 24 else [end]
    for pg in pages:
        try:
            raw = _get(JMA_URL.format(m=pg.month, y=pg.year))
        except Exception as exc:
            print(f"Lluvia: JMA ClimatView {pg:%Y-%m} no disponible ({exc})")
            continue
        for enc in ("utf-8", "cp932", "euc-jp"):
            try:
                html = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            continue
        # Tabla unica por mes: 年月 | T media | T max | T min | lluvia (mm) | normal T media | normal lluvia | SPI 3/6/12
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", html, flags=re.I | re.S):
            cells = [re.sub(r"<[^>]+>", " ", c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, flags=re.I | re.S)]
            cells = [re.sub(r"\s+", " ", c).strip() for c in cells]
            if len(cells) < 7:
                continue
            m = re.match(r"(\d{4})年\s*(\d{1,2})月", cells[0])
            if not m:
                continue
            y, mo = int(m.group(1)), int(m.group(2))

            def num(x):
                try:
                    return float(x)
                except ValueError:
                    return None

            val, nor = num(cells[4]), num(cells[6])
            if nor is None:
                continue
            if val is not None and val >= 0:
                rows[(y, mo)] = (val, nor)
            elif (y, mo) not in rows:
                rows[(y, mo)] = (None, nor)
    df = pd.DataFrame([{"year": y, "month": mo, "mm": v, "normal": n} for (y, mo), (v, n) in sorted(rows.items())])
    if not df.empty and df["normal"].sum() < 500:
        # la normal anual de lluvia en Resistencia ronda 1300 mm: valores chicos son de otra tabla (temperatura)
        print("Lluvia: JMA ClimatView devolvio valores que no son de precipitacion; se descartan.")
        df = df.iloc[0:0]
    if df.empty:
        if cache is not None and cache.exists():
            cached = pd.read_csv(cache)
            if not cached.empty and cached["normal"].sum() >= 500:
                return cached, "SMN (CLIMAT) via JMA ClimatView (cache)"
        return None, "JMA ClimatView no disponible"
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False)
    return df, "SMN (CLIMAT) via JMA ClimatView"


def monthly(daily: pd.DataFrame | None, today: date) -> pd.DataFrame:
    """Totales mensuales con cobertura de dias; incompleto si cubre menos de MIN_COVERAGE."""
    if daily is None or daily.empty:
        return pd.DataFrame(columns=["year", "month", "mm", "days", "complete"])
    d = daily.copy()
    d["year"], d["month"] = d["date"].dt.year, d["date"].dt.month
    g = d.groupby(["year", "month"]).agg(mm=("mm", "sum"), days=("mm", "size")).reset_index()

    def expected(r):
        n = calendar.monthrange(int(r.year), int(r.month))[1]
        if (int(r.year), int(r.month)) == (today.year, today.month):
            n = max(1, today.day - 1)
        return n

    g["complete"] = g.apply(lambda r: r.days >= MIN_COVERAGE * expected(r), axis=1)
    return g


def build(workdir: Path, today: date | None = None) -> dict:
    """Arma las series mensuales y el contraste entre fuentes."""
    today = today or datetime.now(timezone.utc).date()
    ssah = load_ssah()
    jma, jma_src = fetch_jma(today, cache=workdir / "jma_climat_87155.csv")
    ghcn, ghcn_src = fetch_ghcn(workdir / "ghcn_87155_prcp.csv")
    m_ref = monthly(ghcn, today)
    # si GHCN no trae los ultimos meses, se completa con GSOD
    years = sorted({today.year - 2, today.year - 1, today.year})
    gsod, gsod_src = fetch_gsod(years, workdir)
    m_gsod = monthly(gsod, today)
    comparison = []
    for r in ssah.itertuples():
        row = {"anio": int(r.year), "mes": int(r.month), "ssah_mm": round(r.mm, 1)}
        if jma is not None:
            hit = jma[(jma.year == r.year) & (jma.month == r.month)]
            if not hit.empty and pd.notna(hit.iloc[0].mm):
                row["smn_climat_mm"] = float(hit.iloc[0].mm)
                row["dif_mm"] = round(r.mm - float(hit.iloc[0].mm), 1)
        for name, mdf in (("ghcn", m_ref), ("gsod", m_gsod)):
            hit = mdf[(mdf.year == r.year) & (mdf.month == r.month)]
            if not hit.empty:
                h = hit.iloc[0]
                row[f"{name}_mm"] = round(float(h.mm), 1)
                row[f"{name}_dias"] = int(h.days)
                row[f"{name}_completo"] = bool(h.complete)
        comparison.append(row)
    # referencia mensual (contraste y meses sin registro SSAH): CLIMAT > GHCN > GSOD, solo meses completos
    ref: dict[tuple[int, int], tuple[float, str]] = {}
    for mdf, label in ((m_gsod, "NOAA GSOD"), (m_ref, "NOAA GHCN-Daily")):
        for r in mdf.itertuples():
            if r.complete:
                ref[(int(r.year), int(r.month))] = (float(r.mm), label)
    normals: dict[int, float] = {}
    if jma is not None:
        for r in jma.itertuples():
            normals[int(r.month)] = float(r.normal)
            if pd.notna(r.mm):
                ref[(int(r.year), int(r.month))] = (float(r.mm), "SMN CLIMAT (JMA)")
    return {"ssah": ssah, "ref": ref, "normals": normals, "jma_source": jma_src, "ghcn_source": ghcn_src,
            "gsod_source": gsod_src, "comparison": comparison, "today": today}


def write_json(data: dict, out: Path) -> None:
    payload = {
        "generado_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "serie_principal": "Registro mensual SSAH (data/Registro_Anual_de_Precipitaciones_SSAH.xlsx)",
        "contraste": [data["jma_source"], data["ghcn_source"], data["gsod_source"]],
        "normal_1991_2020_mm": data["normals"],
        "criterio_mes_completo": f">= {int(MIN_COVERAGE * 100)} % de dias reportados",
        "comparacion_mensual": data["comparison"],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out)


def draw_panel(ax, data: dict | None, start, end, style: dict) -> None:
    """Barras mensuales de lluvia alineadas con el eje de fechas del grafico de arriba."""
    import matplotlib.dates as mdates

    start, end = pd.Timestamp(start), pd.Timestamp(end)
    ax.set_xlim(start, end)
    ax.grid(True, axis="y", color=style["grid"], linewidth=0.6, alpha=0.7)
    ax.tick_params(labelsize=8.5, colors=style["muted"])
    for spine in ax.spines.values():
        spine.set_color(style["grid"])
    ax.set_ylabel("mm/mes", fontsize=8.5, color=style["muted"])
    if data is None:
        ax.text(0.5, 0.5, "Lluvia observada no disponible", transform=ax.transAxes, ha="center", va="center",
                fontsize=9, color=style["muted"])
        return
    today = data["today"]
    ssah = {(int(r.year), int(r.month)): float(r.mm) for r in data["ssah"].itertuples()}
    ref = {k: v for k, (v, _src) in data["ref"].items()}
    normals = data.get("normals", {})
    used_normal = False
    month = pd.Timestamp(start.year, start.month, 1)
    vmax = 0.0
    used_ssah = used_ref = used_marker = False
    n_months = 0
    while month <= end:
        key = (month.year, month.month)
        nxt = month + pd.offsets.MonthBegin(1)
        x0, x1 = max(month, start), min(nxt, end)
        width = (x1 - x0).total_seconds() / 86400.0
        n_months += 1
        partial = key == (today.year, today.month)
        if key in ssah:
            v = ssah[key]
            ax.bar(x0, v, width=width * 0.92, align="edge", color="#2563eb", alpha=0.55 if partial else 0.85,
                   hatch="//" if partial else None, edgecolor="white", linewidth=0.5)
            used_ssah = True
        elif key in ref:
            v = ref[key]
            ax.bar(x0, v, width=width * 0.92, align="edge", color="#93c5fd", edgecolor="#2563eb", linewidth=0.6)
            used_ref = True
        else:
            v = None
        if month.month in normals and width >= 10 and key <= (today.year, today.month):
            ax.hlines(normals[month.month], x0 + pd.Timedelta(days=width * 0.06), x0 + pd.Timedelta(days=width * 0.86),
                      colors="#64748b", linewidth=1.6, linestyles="-", zorder=3)
            used_normal = True
        if key in ssah and key in ref:
            ax.plot(x0 + pd.Timedelta(days=width / 2), ref[key], marker="D", markersize=4.5, color=style["ink"],
                    linestyle="none", zorder=4)
            used_marker = True
        if v is not None:
            vmax = max(vmax, v, ref.get(key, 0), normals.get(month.month, 0))
            if width >= 20 and n_months <= 40:
                ax.text(x0 + pd.Timedelta(days=width / 2), v, f"{v:.0f}" + ("*" if partial else ""), ha="center",
                        va="bottom", fontsize=7, color=style["ink"])
        month = nxt
    ax.set_ylim(0, max(50.0, vmax * 1.22))
    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = []
    if used_ssah:
        handles.append(Patch(facecolor="#2563eb", alpha=0.85, label="Registro SSAH"))
    if used_ref:
        handles.append(Patch(facecolor="#93c5fd", edgecolor="#2563eb", label="SMN Resistencia Aero (sin registro SSAH)"))
    if used_marker:
        handles.append(Line2D([], [], marker="D", markersize=4.5, color=style["ink"], linestyle="none",
                              label="SMN Resistencia Aero (contraste)"))
    if used_normal:
        handles.append(Line2D([], [], color="#64748b", linewidth=1.6, label="Normal 1991–2020 (SMN)"))
    if (today.year, today.month) in ssah and start <= pd.Timestamp(today) <= end + pd.Timedelta(days=31):
        handles.append(Patch(facecolor="#2563eb", alpha=0.55, hatch="//", edgecolor="white", label="* mes en curso, parcial"))
    if handles:
        ax.legend(handles=handles, fontsize=7, frameon=False, loc="upper left", ncol=min(len(handles), 2),
                  handlelength=1.4, columnspacing=1.0)
    ax.set_ylim(0, max(50.0, vmax * (1.22 + 0.22 * ((len(handles) + 1) // 2))))
    ax.set_title("Lluvia mensual observada en Resistencia", loc="left", fontsize=9, color=style["ink"])
