#!/usr/bin/env python3
"""Animacion de rios atmosfericos y SALLJ: ultimos 3 dias (analisis) y proximos 3 dias (pronostico).

Misma lectura que el mapa estatico «Rios atmosfericos y SALLJ» (IVT 1000-500 hPa sombreado y en contornos,
flechas de transporte y viento en 850 hPa como aproximacion del SALLJ), cuadro a cuadro cada 6 h:
  -72 h a 0 h: analisis GFS 0,5° (ciclos de las ultimas 72 h; si falta un analisis se usa el +6 h del ciclo previo)
  +6 h a +72 h: pronostico GFS 0,5° del ultimo ciclo completo.
Reutiliza la descarga y la cache del modulo de humedad de Resistencia (work/humedad_resistencia).

Salidas: public/maps/ar_sallj_animacion_latest.gif y public/data/ar_sallj_animacion_latest.json.
Fuente: NOAA GFS via NOMADS. Las categorias AR son potenciales por magnitud de IVT (requieren duracion y geometria).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_moisture_origin_module as mo  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_GIF = ROOT / "public" / "maps" / "ar_sallj_animacion_latest.gif"
OUT_JSON = ROOT / "public" / "data" / "ar_sallj_animacion_latest.json"
DOMAIN = (-82.0, -42.0, -42.0, -10.0)
PLATA_DOMAIN = (-66.5, -47.0, -38.0, -18.0)     # igual que el mapa estatico
NEA_DOMAIN = (-64.5, -52.0, -31.5, -21.0)
PAST_H, FUT_H, STEP_H = 72, 72, 6
IVT_LEVELS = [0, 150, 250, 500, 750, 1000, 1250, 1500]
WIND_LEVELS = [25, 35, 45, 55]                   # km/h, como el mapa estatico


def ar_category(v: float) -> str:
    for thr, cat in ((1250, "AR Cat 5 potencial"), (1000, "AR Cat 4 potencial"), (750, "AR Cat 3 potencial"),
                     (500, "AR Cat 2 potencial"), (250, "AR Cat 1 potencial")):
        if v >= thr:
            return cat
    return "sin umbral AR"


def box_max(field, lat, lon, box):
    lon0, lon1, lat0, lat1 = box
    m = (lat[:, None] >= lat0) & (lat[:, None] <= lat1) & (lon[None, :] >= lon0) & (lon[None, :] <= lon1)
    vals = np.where(m, field, np.nan)
    return float(np.nanmax(vals)) if np.isfinite(vals).any() else float("nan")


def fields(frame):
    qu, qv = mo.ivt(frame)
    mag = np.hypot(qu, qv)
    k = mo.LEVELS.index(850)
    wind = np.hypot(frame["u"][k], frame["v"][k]) * 3.6
    if frame.get("orog") is not None:
        wind = np.where(frame["gh"][k] >= frame["orog"], wind, np.nan)   # 850 hPa bajo el terreno (Andes)
    return qu, qv, mag, wind


def draw(frame, kind, lead_h, init, idx, total, geom):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    lat, lon = frame["lat"], frame["lon"]
    qu, qv, mag, wind = fields(frame)
    pc = ccrs.PlateCarree()
    fig = plt.figure(figsize=(11.2, 9.6), facecolor="#f8fafc")
    ax = fig.add_axes([0.055, 0.17, 0.78, 0.72], projection=pc)
    ax.set_extent(DOMAIN, crs=pc)
    try:
        ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#e8f3f6", zorder=0)
        ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f3ede1", alpha=0.72, zorder=0.5)
    except Exception:  # noqa: BLE001
        pass
    cf = ax.contourf(lon, lat, mag, levels=IVT_LEVELS, cmap="YlGnBu", extend="max", transform=pc, zorder=2)
    cs = ax.contour(lon, lat, mag, levels=[250, 500, 750, 1000, 1250], colors="#0f172a",
                    linewidths=[0.6, 0.9, 1.1, 1.3, 1.5], transform=pc, zorder=4)
    ax.clabel(cs, inline=True, fmt="%d", fontsize=7.5)
    ws = ax.contour(lon, lat, wind, levels=WIND_LEVELS, colors=["#f59e0b", "#ea580c", "#dc2626", "#7f1d1d"],
                    linewidths=1.05, transform=pc, zorder=5)
    ax.clabel(ws, inline=True, fmt="%d km/h", fontsize=7.5)
    sel_lat = (lat >= DOMAIN[2]) & (lat <= DOMAIN[3])
    sel_lon = (lon >= DOMAIN[0]) & (lon <= DOMAIN[1])
    la, lo = lat[sel_lat][::3], lon[sel_lon][::3]
    ax.quiver(lo, la, qu[np.ix_(sel_lat, sel_lon)][::3, ::3], qv[np.ix_(sel_lat, sel_lon)][::3, ::3], transform=pc,
              color="#0f172a", alpha=0.6, width=0.0022, scale=16000, zorder=6)
    try:
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.7, edgecolor="#172526", zorder=7)
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.48, edgecolor="#334155", zorder=7)
    except Exception:  # noqa: BLE001
        pass
    if geom is not None:
        ax.add_geometries([geom], pc, facecolor="none", edgecolor="#020617", linewidth=1.8, zorder=8)
    for (lon0, lon1, lat0, lat1), label, color in ((PLATA_DOMAIN, "Cuenca del Plata", "#7c2d12"), (NEA_DOMAIN, "NEA", "#0f766e")):
        ax.plot([lon0, lon1, lon1, lon0, lon0], [lat0, lat0, lat1, lat1, lat0], color=color, linewidth=1.7, transform=pc, zorder=9)
        ax.text(lon0 + 0.5, lat1 - 0.9, label, color=color, fontsize=8.5, weight="bold", transform=pc, zorder=9)
    mo.mark_resistencia(ax, pc, size=90)
    gl = ax.gridlines(draw_labels=True, linewidth=0.35, linestyle="--", color="#64748b", alpha=0.45)
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {"size": 8}
    cax = fig.add_axes([0.86, 0.25, 0.022, 0.52])
    fig.colorbar(cf, cax=cax).set_label("IVT (kg m⁻¹ s⁻¹)")

    valid = frame["valid"]
    local = valid - timedelta(hours=3)
    if kind == "análisis":
        badge, bcolor = f"ANÁLISIS · {lead_h:+d} h", "#334155"
    else:
        badge, bcolor = f"PRONÓSTICO · +{lead_h} h", "#b45309"
    fig.text(0.055, 0.952, "Ríos atmosféricos y SALLJ · últimos 3 días y próximos 3 días", fontsize=15, weight="bold")
    fig.text(0.055, 0.925, f"Válido {valid:%d/%m/%Y %H} UTC ({local:%d/%m %H} h Argentina) · GFS 0,5° ciclo {init:%d/%m %H}Z",
             fontsize=10)
    fig.text(0.835, 0.925, badge, fontsize=10.5, weight="bold", color="white", ha="right",
             bbox={"boxstyle": "round,pad=0.35", "facecolor": bcolor, "edgecolor": "none"})
    lat_, lon_ = lat, lon
    m_plata = box_max(mag, lat_, lon_, PLATA_DOMAIN)
    m_nea = box_max(mag, lat_, lon_, NEA_DOMAIN)
    w_plata = box_max(wind, lat_, lon_, PLATA_DOMAIN)
    fig.text(0.055, 0.118, f"Máx. IVT Plata: {m_plata:.0f} kg m⁻¹ s⁻¹ ({ar_category(m_plata)}) · Máx. IVT NEA: {m_nea:.0f} · "
             f"Máx. viento 850 hPa Plata: {w_plata:.0f} km/h", fontsize=10, weight="bold")
    # linea de tiempo: pasado (gris) y futuro (ambar), con el cuadro actual marcado
    tax = fig.add_axes([0.055, 0.075, 0.78, 0.022])
    tax.set_xlim(-PAST_H, FUT_H)
    tax.set_ylim(0, 1)
    tax.axvspan(-PAST_H, 0, color="#cbd5e1")
    tax.axvspan(0, FUT_H, color="#fde68a")
    tax.axvline(0, color="#0f172a", linewidth=1.2)
    tax.plot([lead_h], [0.5], marker="v", markersize=11, color="#0f172a", clip_on=False, transform=tax.transData)
    tax.set_yticks([])
    tax.set_xticks(range(-PAST_H, FUT_H + 1, 24))
    tax.set_xticklabels([f"{h:+d} h" if h else "ahora" for h in range(-PAST_H, FUT_H + 1, 24)], fontsize=7.5)
    for spine in tax.spines.values():
        spine.set_visible(False)
    fig.text(0.055, 0.022, "Sombreado y contornos negros: IVT 1000–500 hPa; flechas: dirección del transporte. Contornos naranja-rojo: viento en 850 hPa "
             "(aproximación del SALLJ).\nCategorías AR potenciales por magnitud (requieren duración y geometría). Fuente: NOAA GFS vía NOMADS; "
             "análisis hasta «ahora», luego pronóstico.", fontsize=7.6, color="#475569")
    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig.savefig(buf, format="png", dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    stats = {"valid": valid.isoformat(), "kind": kind, "leadHours": lead_h, "ivtMaxPlata": round(m_plata),
             "ivtMaxNea": round(m_nea), "arCategoryPlata": ar_category(m_plata), "wind850MaxPlataKmh": round(w_plata)}
    return Image.open(buf).convert("RGB"), stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", default=str(mo.WORKDIR))
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    workdir = Path(a.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    log: list[str] = []
    init = mo.find_latest_cycle(workdir, a.timeout, a.offline, log)
    if init is None:
        print("ERROR: no hay un ciclo GFS disponible; se conserva la animación anterior.")
        return 2
    try:
        from generate_south_america_context_map import argentina_geometry
        geom = argentina_geometry()
    except Exception as exc:  # noqa: BLE001
        print(f"Aviso: sin contorno de Argentina ({exc})")
        geom = None

    plan = []
    for h in range(-PAST_H, 0 + 1, STEP_H):
        plan.append(("análisis", h, init + timedelta(hours=h)))
    for h in range(STEP_H, FUT_H + 1, STEP_H):
        plan.append(("pronóstico", h, init))
    images, stats, missing = [], [], []
    for kind, h, cyc in plan:
        if kind == "análisis":
            path, fh = mo.get_file(workdir, cyc, 0, a.timeout, a.offline, log), 0
            if path is None:
                path, fh = mo.get_file(workdir, cyc - timedelta(hours=6), 6, a.timeout, a.offline, log), 6
        else:
            path, fh = mo.get_file(workdir, cyc, h, a.timeout, a.offline, log), h
        if path is None:
            missing.append(f"{kind} {h:+d} h")
            continue
        try:
            frame = mo.read_frame(path, fh)
        except Exception as exc:  # noqa: BLE001
            missing.append(f"{kind} {h:+d} h ({exc})")
            continue
        im, st = draw(frame, kind, h, init, len(images), len(plan), geom)
        images.append(im)
        stats.append(st)
        print(f"cuadro {kind} {h:+d} h: IVT Plata {st['ivtMaxPlata']} · SALLJ {st['wind850MaxPlataKmh']} km/h")
    if len(images) < 6:
        print(f"ERROR: solo {len(images)} cuadros disponibles; se conserva la animación anterior. Faltan: {missing}")
        return 2
    # pausa mas larga en el cuadro "ahora" y en el ultimo
    durations = [700] * len(images)
    for i, st in enumerate(stats):
        if st["kind"] == "análisis" and st["leadHours"] == 0:
            durations[i] = 2200
    durations[-1] = 2200
    base = images[0].size
    pal = [im.resize(base).convert("P", palette=Image.ADAPTIVE, colors=255) for im in images]
    OUT_GIF.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_GIF.with_name(OUT_GIF.stem + ".tmp.gif")
    pal[0].save(tmp, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True)
    os.replace(tmp, OUT_GIF)
    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "source": "NOAA GFS 0,5° (NOMADS)",
        "init": init.isoformat(),
        "period": {"from": stats[0]["valid"], "to": stats[-1]["valid"]},
        "frames": stats,
        "missing": missing,
        "status": "Actualizado" if not missing else "Parcial",
        "image": "/public/maps/ar_sallj_animacion_latest.gif",
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    t = OUT_JSON.with_suffix(".json.tmp")
    t.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(t, OUT_JSON)
    print(f"Animacion AR/SALLJ: {len(images)} cuadros ({payload['status']}) -> {OUT_GIF}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
