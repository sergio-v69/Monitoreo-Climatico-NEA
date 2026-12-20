#!/usr/bin/env python3
"""Create a professional placeholder map for the wide VP200 context panel."""

from __future__ import annotations

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "public" / "maps" / "vp200_context_pacifico_sudamerica_pendiente.png"


def synthetic_vp200(lon2d: np.ndarray, lat2d: np.ndarray) -> np.ndarray:
    wave = 2.2 * np.sin(np.deg2rad((lon2d + 145) * 1.7)) * np.cos(np.deg2rad(lat2d * 2.6))
    pacific = -2.8 * np.exp(-(((lon2d + 150) / 26) ** 2 + (lat2d / 12) ** 2))
    south_america = 2.0 * np.exp(-(((lon2d + 62) / 22) ** 2 + ((lat2d + 22) / 18) ** 2))
    subtropical = -1.2 * np.exp(-(((lon2d + 95) / 34) ** 2 + ((lat2d + 35) / 14) ** 2))
    return wave + pacific + south_america + subtropical


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    lon = np.linspace(-180, -20, 321)
    lat = np.linspace(-60, 30, 181)
    lon2d, lat2d = np.meshgrid(lon, lat)
    field = synthetic_vp200(lon2d, lat2d)
    levels = np.arange(-5, 5.5, 0.5)

    fig = plt.figure(figsize=(15.5, 8.2))
    ax = fig.add_axes([0.045, 0.18, 0.91, 0.72], projection=ccrs.PlateCarree())
    ax.set_extent((-180, -20, -60, 30), crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#edf5f6", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f4f1e8", zorder=3)
    cf = ax.contourf(
        lon,
        lat,
        field,
        levels=levels,
        cmap="BrBG_r",
        norm=TwoSlopeNorm(vmin=-5, vcenter=0, vmax=5),
        extend="both",
        transform=ccrs.PlateCarree(),
        zorder=1,
    )
    contours = ax.contour(
        lon,
        lat,
        field,
        levels=levels,
        colors="#1f2933",
        linewidths=0.42,
        alpha=0.72,
        transform=ccrs.PlateCarree(),
        zorder=2,
    )
    ax.clabel(contours, inline=True, fontsize=7, fmt="%.1f")

    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.9, edgecolor="#172526", zorder=4)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.55, edgecolor="#36494a", zorder=4)

    nino_lon = [-170, -120, -120, -170, -170]
    nino_lat = [-5, -5, 5, 5, -5]
    ax.plot(nino_lon, nino_lat, color="#7c2d12", linewidth=2.1, linestyle="--", transform=ccrs.PlateCarree(), zorder=6)
    ax.text(-145, 7.2, "Niño 3.4", color="#7c2d12", fontsize=11, weight="bold", ha="center", transform=ccrs.PlateCarree(), zorder=6)

    gl = ax.gridlines(draw_labels=True, linewidth=0.35, linestyle="--", color="#6b7f82", alpha=0.55)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 9, "color": "#425557"}
    gl.ylabel_style = {"size": 9, "color": "#425557"}

    ax.set_title("VP200 200 hPa - contexto Pacífico tropical y Sudamérica", loc="left", fontsize=15, weight="bold")
    ax.set_title("Plantilla provisional | reemplazar por corrida real", loc="right", fontsize=10, color="#5d6e70")
    cax = fig.add_axes([0.16, 0.085, 0.68, 0.035])
    cbar = fig.colorbar(cf, cax=cax, orientation="horizontal")
    cbar.set_label("Anomalía de potencial de velocidad en 200 hPa (10^6 m2 s-1)")
    fig.text(
        0.01,
        0.015,
        "Mapa base profesional con campo sintético solo como placeholder visual. No usar para diagnóstico meteorológico.",
        fontsize=9,
        color="#5d6e70",
    )
    fig.savefig(OUTPUT, dpi=300)
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
