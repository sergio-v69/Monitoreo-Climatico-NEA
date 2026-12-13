#!/usr/bin/env python3
"""Generate a preliminary SALLJ-SACZ moisture diagnostic map.

The product uses the existing ECMWF Open Data pressure-level q/u/v GRIB.
It does not diagnose SACZ activity by itself because OLR and precipitation are
not yet ingested operationally. Instead, it visualizes the low-level jet,
integrated vapor transport, and approximate moisture-flux convergence over the
La Plata/NEA sector.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from generate_moisture_transport_map import (
    DEFAULT_GRIB,
    compute_ivt,
    latest_source_file,
    open_grib,
)
from generate_south_america_context_map import ROOT, argentina_geometry


DEFAULT_OUTPUT = ROOT / "public" / "maps" / "sallj_sacz_diagnostic_latest.png"
DEFAULT_METADATA = ROOT / "public" / "data" / "sallj_sacz_diagnostic_latest.json"
MS_TO_KMH = 3.6
DOMAIN = (-78.0, -38.0, -42.0, -8.0)
NEA_DOMAIN = (-64.5, -52.0, -31.5, -21.0)
SALLJ_BOX = (-66.5, -55.0, -24.0, -14.0)
SACZ_BOX = (-55.0, -38.0, -30.0, -15.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate SALLJ-SACZ preliminary diagnostic")
    parser.add_argument("--source-file", default="", help="Optional ECMWF q/u/v pressure-level GRIB")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--metadata-output", default=str(DEFAULT_METADATA))
    return parser.parse_args()


def select_domain(data: xr.DataArray, domain: tuple[float, float, float, float]) -> xr.DataArray:
    lon0, lon1, lat0, lat1 = domain
    lat_slice = slice(lat1, lat0) if data.lat.values[0] > data.lat.values[-1] else slice(lat0, lat1)
    return data.sel(lon=slice(lon0, lon1), lat=lat_slice)


def get_level(ds: xr.Dataset, var: str, level: int) -> xr.DataArray:
    data = ds[var]
    if "step" in data.dims:
        data = data.mean("step", skipna=True)
    level_name = "isobaricInhPa" if "isobaricInhPa" in data.dims else "level"
    return data.sel({level_name: level}, method="nearest").squeeze()


def valid_metadata(ds: xr.Dataset) -> dict:
    init = str(ds.time.values)[:16] if "time" in ds.coords else ""
    if "valid_time" in ds.coords:
        valid_values = ds.valid_time.values
        valid = f"{str(valid_values[0])[:16]} a {str(valid_values[-1])[:16]}"
    else:
        valid = ""
    return {"init": init, "valid": valid, "source": "ECMWF Open Data"}


def moisture_flux_convergence(ivt_u: xr.DataArray, ivt_v: xr.DataArray) -> xr.DataArray:
    """Approximate -div(IVT) on a latitude-longitude grid."""
    lat_rad = np.deg2rad(ivt_u.lat)
    meters_per_deg_lat = 111_320.0
    meters_per_deg_lon = 111_320.0 * np.cos(lat_rad)
    dudx = ivt_u.differentiate("lon") / meters_per_deg_lon
    dvdy = ivt_v.differentiate("lat") / meters_per_deg_lat
    conv = -(dudx + dvdy) * 1.0e5
    return conv.rename("ivt_convergence")


def draw_box(ax, box: tuple[float, float, float, float], label: str, color: str) -> None:
    lon0, lon1, lat0, lat1 = box
    ax.plot([lon0, lon1, lon1, lon0, lon0], [lat0, lat0, lat1, lat1, lat0], color=color, linewidth=2.0, transform=ccrs.PlateCarree(), zorder=8)
    ax.text(lon0 + 0.4, lat1 + 0.5, label, color=color, fontsize=9, weight="bold", transform=ccrs.PlateCarree(), zorder=9)


def plot(ds: xr.Dataset, output: Path, metadata_output: Path) -> dict:
    ivt, ivt_u, ivt_v, ivt_meta = compute_ivt(ds)
    u850 = get_level(ds, "u", 850)
    v850 = get_level(ds, "v", 850)
    wind850 = (np.hypot(u850, v850) * MS_TO_KMH).rename("wind850_kmh")
    conv = moisture_flux_convergence(ivt_u, ivt_v)

    data_ivt = select_domain(ivt, DOMAIN)
    data_u = select_domain(ivt_u, DOMAIN)
    data_v = select_domain(ivt_v, DOMAIN)
    data_wind = select_domain(wind850, DOMAIN)
    data_conv = select_domain(conv, DOMAIN)

    sallj_wind = select_domain(wind850, SALLJ_BOX)
    nea_ivt = select_domain(ivt, NEA_DOMAIN)
    nea_conv = select_domain(conv, NEA_DOMAIN)
    max_sallj_kmh = float(np.nanmax(sallj_wind.values))
    max_nea_ivt = float(np.nanmax(nea_ivt.values))
    mean_nea_conv = float(np.nanmean(nea_conv.values))
    sallj_flag = max_sallj_kmh >= 43.2
    ar_flag = max_nea_ivt >= 250.0
    conv_flag = mean_nea_conv > 0.0

    projection = ccrs.PlateCarree()
    meta = valid_metadata(ds)

    def make_map(title: str, subtitle: str):
        fig = plt.figure(figsize=(12, 8), facecolor="#f8fafc")
        ax = fig.add_axes([0.075, 0.23, 0.85, 0.63], projection=projection)
        ax.set_extent(DOMAIN, crs=projection)
        ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#eef6f7", zorder=0)
        ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f6f1e8", zorder=0)
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.6, edgecolor="#1f2937", zorder=5)
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.35, edgecolor="#475569", zorder=5)
        ax.add_geometries([argentina_geometry()], projection, facecolor="none", edgecolor="black", linewidth=1.6, zorder=7)
        draw_box(ax, SALLJ_BOX, "SALLJ", "#7c2d12")
        draw_box(ax, SACZ_BOX, "SACZ ref.", "#0f766e")
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, linestyle="--", color="#64748b", alpha=0.5)
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {"size": 9}
        gl.ylabel_style = {"size": 9}
        fig.suptitle(title, x=0.075, y=0.96, ha="left", fontsize=17, weight="bold")
        fig.text(0.075, 0.915, subtitle, fontsize=10, color="#475569")
        fig.text(0.075, 0.035, f"Inicialización {meta['init']} UTC · Validez {meta['valid']} · ECMWF Open Data", fontsize=9, color="#475569")
        return fig, ax

    fig1, ax1 = make_map("Transporte integrado de vapor (IVT)", "Sombreado: intensidad del transporte. Flechas: dirección del flujo integrado en la columna.")
    im1 = ax1.contourf(data_ivt.lon, data_ivt.lat, data_ivt, levels=np.linspace(0, max(500, np.nanpercentile(data_ivt, 98)), 16), cmap="YlGnBu", extend="max", transform=projection)
    step_lat = max(1, int(len(data_ivt.lat) / 20))
    step_lon = max(1, int(len(data_ivt.lon) / 22))
    ax1.quiver(data_ivt.lon.values[::step_lon], data_ivt.lat.values[::step_lat], data_u.values[::step_lat, ::step_lon], data_v.values[::step_lat, ::step_lon], transform=projection, color="#102a43", width=0.002, scale=14000, alpha=0.72)
    ax1.set_title("IVT y direccion del transporte de humedad", loc="left", fontsize=12, weight="bold")
    cb1 = fig1.colorbar(im1, ax=ax1, orientation="horizontal", pad=0.12, fraction=0.055)
    cb1.set_label("IVT (kg m⁻¹ s⁻¹)")
    fig1.text(0.075, 0.105, "Interpretación: corredores intensos representan mayor transporte de humedad. Para lluvia se requiere además convergencia y ascenso.", fontsize=9.5, color="#334155", wrap=True)
    fig1.savefig(output.with_name("sallj_sacz_ivt_latest.png"), dpi=180, bbox_inches="tight")
    plt.close(fig1)

    fig2, ax2 = make_map("Viento a 850 hPa · referencia SALLJ", "Rapidez del viento en niveles bajos, en km/h. El recuadro marca el corredor de referencia.")
    im2 = ax2.contourf(data_wind.lon, data_wind.lat, data_wind, levels=np.arange(0, 201, 15), cmap="turbo", extend="max", transform=projection)
    cs2 = ax2.contour(data_wind.lon, data_wind.lat, data_wind, levels=[43, 54, 72], colors=["#111827", "#7c2d12", "#991b1b"], linewidths=[1.0, 1.4, 1.8], transform=projection)
    ax2.clabel(cs2, inline=True, fontsize=7, fmt="%.0f km/h")
    ax2.set_title("Viento 850 hPa · nucleo SALLJ", loc="left", fontsize=12, weight="bold")
    cb2 = fig2.colorbar(im2, ax=ax2, orientation="horizontal", pad=0.12, fraction=0.055)
    cb2.set_label("Velocidad del viento a 850 hPa (km/h)")
    fig2.text(0.075, 0.105, "Interpretación: un máximo de rapidez no basta para diagnosticar SALLJ; también se verifican dirección predominante del norte y cizalladura vertical.", fontsize=9.5, color="#334155", wrap=True)
    fig2.savefig(output.with_name("sallj_sacz_wind850_latest.png"), dpi=180, bbox_inches="tight")
    plt.close(fig2)

    fig3, ax3 = make_map("Convergencia aproximada del transporte de humedad", "Positivo: convergencia de IVT. Negativo: divergencia de IVT.")
    vmax_conv = max(8.0, float(np.nanpercentile(np.abs(data_conv.values), 96)))
    im3 = ax3.contourf(data_conv.lon, data_conv.lat, data_conv, levels=np.linspace(-vmax_conv, vmax_conv, 17), cmap="BrBG", extend="both", transform=projection)
    ax3.contour(data_ivt.lon, data_ivt.lat, data_ivt, levels=[250, 500, 750], colors="#111827", linewidths=0.65, alpha=0.7, transform=projection)
    ax3.set_title("Convergencia aproximada de IVT", loc="left", fontsize=12, weight="bold")
    cb3 = fig3.colorbar(im3, ax=ax3, orientation="horizontal", pad=0.12, fraction=0.055)
    cb3.set_label("−div(IVT) × 10⁻⁵ (kg m⁻² s⁻¹)")
    fig3.text(0.075, 0.105, "Interpretación: la convergencia puede favorecer ascenso del aire húmedo. Este campo aproximado no es precipitación observada ni prevista.", fontsize=9.5, color="#334155", wrap=True)
    fig3.savefig(output.with_name("sallj_sacz_convergence_latest.png"), dpi=180, bbox_inches="tight")
    plt.close(fig3)

    diagnostic = "Vigilancia aumentada" if sum([sallj_flag, ar_flag, conv_flag]) >= 2 else "Vigilancia normal"
    rows = [
        ("Diagnostico preliminar", diagnostic),
        ("Max SALLJ box 850 hPa", f"{max_sallj_kmh:.1f} km/h ({'supera 43 km/h' if sallj_flag else 'bajo umbral 43 km/h'})"),
        ("Max IVT NEA/Plata", f"{max_nea_ivt:.0f} kg m⁻¹ s⁻¹ ({'umbral AR potencial' if ar_flag else 'sin umbral AR'})"),
        ("Convergencia media NEA", f"{mean_nea_conv:+.2f} × 10⁻⁵ kg m⁻² s⁻¹ ({'convergente' if conv_flag else 'neutra/divergente'})"),
        ("Inicializacion", f"{meta['init']} UTC"),
        ("Validez", meta["valid"]),
        ("Uso correcto", "Producto diagnostico: no confirma SACZ activa ni lluvia extrema sin OLR, precipitacion, frentes e inestabilidad."),
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    fig_overview, ax_overview = plt.subplots(figsize=(10, 3.2), facecolor="#f8fafc")
    ax_overview.axis("off")
    ax_overview.text(0.02, 0.86, "Diagnóstico SALLJ–SACZ · resumen", fontsize=17, weight="bold", transform=ax_overview.transAxes)
    ax_overview.text(0.02, 0.62, f"{diagnostic} · SALLJ {max_sallj_kmh:.0f} km/h · IVT NEA {max_nea_ivt:.0f} kg m⁻¹ s⁻¹", fontsize=12, transform=ax_overview.transAxes)
    ax_overview.text(0.02, 0.36, f"Init {meta['init']} UTC · Válido {meta['valid']} · {meta['source']}", fontsize=10, color="#475569", transform=ax_overview.transAxes)
    ax_overview.text(0.02, 0.08, "SACZ se indica como zona de referencia; no se diagnostica actividad sin OLR y precipitación.", fontsize=9, color="#475569", transform=ax_overview.transAxes)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig_overview.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig_overview)

    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "image": "/public/maps/sallj_sacz_diagnostic_latest.png",
        "images": {
            "ivt": "/public/maps/sallj_sacz_ivt_latest.png",
            "wind850": "/public/maps/sallj_sacz_wind850_latest.png",
            "convergence": "/public/maps/sallj_sacz_convergence_latest.png",
        },
        "source": "ECMWF Open Data",
        "init": meta["init"],
        "valid": meta["valid"],
        "maxSallj850Kmh": max_sallj_kmh,
        "maxIvtNea": max_nea_ivt,
        "meanNeaIvtConvergence": mean_nea_conv,
        "salljFlag": sallj_flag,
        "arPotentialFlag": ar_flag,
        "moistureConvergenceFlag": conv_flag,
        "diagnostic": diagnostic,
        "limitations": [
            "SACZ no se clasifica operacionalmente sin OLR y precipitacion.",
            "La convergencia de IVT es aproximada y depende de la resolucion del campo.",
            "No implica precipitacion directa sin ascenso, inestabilidad y forzantes frontales.",
        ],
    }
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    args = parse_args()
    source = Path(args.source_file) if args.source_file else (DEFAULT_GRIB if DEFAULT_GRIB.exists() else latest_source_file(ROOT))
    ds = open_grib(source)
    payload = plot(ds, Path(args.output), Path(args.metadata_output))
    print(f"Diagnóstico SALLJ-SACZ generado: {args.output}")
    print(f"Metadata SALLJ-SACZ generada: {args.metadata_output}")
    print(f"Diagnostico: {payload['diagnostic']}")


if __name__ == "__main__":
    main()
