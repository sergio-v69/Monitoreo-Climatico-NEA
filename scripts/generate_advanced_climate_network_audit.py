#!/usr/bin/env python3
"""Generate coverage graphics for the advanced climate teleconnection module."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "public" / "maps"
DEFAULT_METADATA_OUTPUT = ROOT / "public" / "data" / "advanced_climate_network_latest.json"


CONNECTIONS = [
    (1, "ENOS", "Walker", "Parcial", "VP200 + Nino 3.4; falta OLR/vientos ecuatoriales"),
    (2, "ENOS", "Chorros", "Parcial", "Nino 3.4 + jet 300 hPa, sin atribucion estadistica"),
    (3, "ENOS", "SAM/AAO", "Cubierto", "Panel Nino 3.4 + AAO/SAM CPC"),
    (4, "ENOS", "MJO", "Pendiente", "Falta indice RMM/OMI operativo"),
    (5, "ENOS", "IOD", "Pendiente", "Falta DMI/IOD operativo"),
    (6, "ENOS", "Rios atmosfericos", "Parcial", "ENOS + IVT/AR potencial"),
    (7, "MJO", "Walker", "Pendiente", "Falta diagnostico MJO y conveccion tropical"),
    (8, "MJO", "SAM/AAO", "Pendiente", "Falta MJO con rezagos 10-15 dias"),
    (9, "MJO", "SALLJ", "Pendiente", "Falta MJO + viento 850 hPa historico"),
    (10, "MJO", "Rios atmosfericos", "Pendiente", "Falta MJO + IVT con rezagos"),
    (11, "IOD", "Circulacion", "Pendiente", "Falta DMI/IOD + respuesta atmosferica"),
    (12, "IOD", "A-SAM", "Pendiente", "Falta metodologia A-SAM local"),
    (13, "IOD", "MJO", "Pendiente", "Falta analisis conjunto IOD-MJO"),
    (14, "SAM", "Vortice polar", "Pendiente", "Falta estratosfera/viento 10 hPa"),
    (15, "SAM", "Frentes frios", "Parcial", "SAM + jet; falta tracking frontal"),
    (16, "SAM", "Rios atmosfericos", "Parcial", "SAM + IVT; falta climatologia AR"),
    (17, "SALLJ", "Amazonia", "Parcial", "Viento 850 + IVT; falta origen de humedad"),
    (18, "SALLJ", "SACZ", "Pendiente", "Falta diagnostico SACZ"),
    (19, "SALLJ", "Sistemas convectivos", "Pendiente", "Falta OLR/radar/precipitacion"),
    (20, "Rios atmosfericos", "Andes", "Parcial", "IVT regional; falta nieve/lluvia orografica"),
    (21, "Rios atmosfericos", "SALLJ", "Cubierto", "Mapa AR/SALLJ con IVT y viento 850 hPa"),
    (22, "Atlantico Sur", "Transporte humedad", "Pendiente", "Falta SST Atlantico Sur"),
    (23, "Bloqueos", "SAM", "Pendiente", "Falta indice de bloqueo"),
    (24, "Ciclones extratropicales", "Rios atmosfericos", "Pendiente", "Falta tracking de ciclones/frentes"),
    (25, "Cambio climatico", "ENOS/SAM/AR", "Pendiente", "Requiere analisis climatologico, no tiempo real"),
    (26, "Precipitaciones", "Cuencas fluviales", "Pendiente", "Falta lluvia observada/caudales"),
    (27, "Embalses", "Crecidas", "Pendiente", "Falta datos operativos de represas"),
]

DELIVERABLES = [
    ("Matriz completa de conexiones", "Cubierto", "Nuevo grafico de cobertura"),
    ("Diagrama de red de teleconexiones", "Cubierto", "Nuevo diagrama de red"),
    ("Mapa transporte humedad sudamericano", "Cubierto", "IVT + TCW"),
    ("Matriz MJO-SAM", "Pendiente", "Requiere MJO RMM/OMI y rezagos"),
    ("Evaluacion IOD-A-SAM", "Pendiente", "Requiere DMI y definicion A-SAM"),
    ("Matriz ENOS-MJO-SAM-IOD", "Parcial", "ENOS/SAM listo; MJO/IOD faltan"),
    ("Efectos reforzadores/compensadores", "Parcial", "Matriz compuesta simple"),
    ("Tabla de desfases temporales", "Pendiente", "Requiere analisis con rezagos"),
    ("Predictibilidad S2S", "Pendiente", "Requiere ensembles/hindcasts"),
    ("Catalogo historico", "Pendiente", "Requiere base de episodios"),
    ("Aplicaciones NEA", "Parcial", "Mapas NEA + IVT/TCW; falta hidrologia"),
    ("Auditoria cientifica independiente", "Parcial", "Cobertura y limitaciones visibles"),
]

STATUS_COLOR = {
    "Cubierto": "#047857",
    "Parcial": "#d97706",
    "Pendiente": "#64748b",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate advanced climate-network coverage audit graphics")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--metadata-output", default=str(DEFAULT_METADATA_OUTPUT))
    return parser.parse_args()


def plot_network(output: Path) -> None:
    nodes = {
        "ENOS": (-0.78, 0.48),
        "Walker": (-0.38, 0.77),
        "MJO": (0.10, 0.73),
        "IOD": (0.62, 0.52),
        "SAM/AAO": (0.62, -0.02),
        "Vortice polar": (0.30, -0.58),
        "Chorros": (-0.12, 0.08),
        "Frentes/ciclones": (0.22, -0.22),
        "AR/IVT": (-0.50, -0.22),
        "SALLJ": (-0.72, -0.58),
        "Amazonia/SACZ": (-0.30, -0.72),
        "NEA/Cuencas": (0.36, -0.78),
        "Atlantico Sur": (-0.88, -0.02),
        "Andes": (-0.90, -0.36),
        "Bloqueos": (0.88, -0.34),
        "Embalses": (0.78, -0.76),
        "Cambio climatico": (0.02, 0.98),
    }
    edges = [
        ("ENOS", "Walker", "1"), ("ENOS", "Chorros", "2"), ("ENOS", "SAM/AAO", "3"),
        ("ENOS", "MJO", "4"), ("ENOS", "IOD", "5"), ("ENOS", "AR/IVT", "6"),
        ("MJO", "Walker", "7"), ("MJO", "SAM/AAO", "8"), ("MJO", "SALLJ", "9"),
        ("MJO", "AR/IVT", "10"), ("IOD", "Chorros", "11"), ("IOD", "SAM/AAO", "12"),
        ("IOD", "MJO", "13"), ("SAM/AAO", "Vortice polar", "14"), ("SAM/AAO", "Frentes/ciclones", "15"),
        ("SAM/AAO", "AR/IVT", "16"), ("SALLJ", "Amazonia/SACZ", "17"),
        ("SALLJ", "Amazonia/SACZ", "18"), ("SALLJ", "Frentes/ciclones", "19"),
        ("AR/IVT", "Andes", "20"), ("AR/IVT", "SALLJ", "21"), ("Atlantico Sur", "AR/IVT", "22"),
        ("Bloqueos", "SAM/AAO", "23"), ("Frentes/ciclones", "AR/IVT", "24"),
        ("Cambio climatico", "ENOS", "25"), ("Frentes/ciclones", "NEA/Cuencas", "26"),
        ("Embalses", "NEA/Cuencas", "27"),
    ]

    fig, ax = plt.subplots(figsize=(15.5, 10.5), facecolor="#f8fafc")
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-0.98, 1.08)
    ax.axis("off")
    ax.set_title("Red avanzada de teleconexiones y mecanismos hidrometeorologicos", loc="left", fontsize=20, weight="bold", pad=18)
    ax.text(-1.06, 0.995, "Numeros: conexiones solicitadas en el modulo avanzado. Color del nodo: fenomeno/area de monitoreo.", fontsize=10, color="#475569")

    for src, dst, label in edges:
        x0, y0 = nodes[src]
        x1, y1 = nodes[dst]
        color = "#94a3b8"
        arrow = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, linewidth=1.1, color=color, alpha=0.55, connectionstyle="arc3,rad=0.08")
        ax.add_patch(arrow)
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, label, fontsize=7.5, color="#334155", ha="center", va="center", bbox={"boxstyle": "round,pad=0.15", "fc": "#ffffff", "ec": "#cbd5e1", "lw": 0.3})

    for name, (x, y) in nodes.items():
        if name in {"ENOS", "MJO", "IOD", "SAM/AAO"}:
            fc = "#ccfbf1"
            ec = "#0f766e"
        elif name in {"AR/IVT", "SALLJ", "Frentes/ciclones", "Chorros"}:
            fc = "#dbeafe"
            ec = "#1d4ed8"
        elif name in {"NEA/Cuencas", "Embalses"}:
            fc = "#fef3c7"
            ec = "#b45309"
        else:
            fc = "#f1f5f9"
            ec = "#475569"
        ax.scatter([x], [y], s=1450, color=fc, edgecolors=ec, linewidths=1.8, zorder=3)
        ax.text(x, y, name, ha="center", va="center", fontsize=9.5, weight="bold", color="#0f172a", zorder=4)

    ax.text(-1.06, -0.94, "Lectura: el diagrama no asigna causalidad automatica ni probabilidad; organiza mecanismos que deben contrastarse con datos y estacionalidad.", fontsize=9, color="#475569")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_coverage(output: Path) -> dict:
    fig = plt.figure(figsize=(16.8, 13.5), facecolor="#f8fafc")
    ax = fig.add_axes([0.035, 0.05, 0.93, 0.89])
    ax.axis("off")
    ax.text(0, 1.035, "Auditoria de cobertura del modulo avanzado", fontsize=20, weight="bold", transform=ax.transAxes)
    ax.text(0, 1.008, "Distingue dato integrado, cobertura parcial e informacion pendiente. No reemplaza una revision bibliografica completa.", fontsize=10, color="#475569", transform=ax.transAxes)

    headers = ["N", "Conexion", "Estado", "Lectura / falta principal"]
    col_x = [0.00, 0.06, 0.52, 0.66]
    widths = [0.05, 0.44, 0.12, 0.32]
    y = 0.965
    row_h = 0.0255
    for x, w, header in zip(col_x, widths, headers):
        ax.add_patch(Rectangle((x, y), w, row_h, transform=ax.transAxes, facecolor="#e2e8f0", edgecolor="#cbd5e1"))
        ax.text(x + 0.006, y + row_h / 2, header, va="center", fontsize=9.2, weight="bold", transform=ax.transAxes)

    counts = {"Cubierto": 0, "Parcial": 0, "Pendiente": 0}
    y -= row_h
    for number, left, right, status, note in CONNECTIONS:
        counts[status] += 1
        bg = "#ffffff" if number % 2 else "#f8fafc"
        for x, w in zip(col_x, widths):
            ax.add_patch(Rectangle((x, y), w, row_h, transform=ax.transAxes, facecolor=bg, edgecolor="#e2e8f0", linewidth=0.6))
        ax.text(col_x[0] + 0.006, y + row_h / 2, str(number), va="center", fontsize=8.1, transform=ax.transAxes)
        ax.text(col_x[1] + 0.006, y + row_h / 2, f"{left} <-> {right}", va="center", fontsize=8.1, transform=ax.transAxes)
        ax.text(col_x[2] + 0.006, y + row_h / 2, status, va="center", fontsize=8.1, weight="bold", color=STATUS_COLOR[status], transform=ax.transAxes)
        ax.text(col_x[3] + 0.006, y + row_h / 2, note, va="center", fontsize=7.6, color="#334155", transform=ax.transAxes)
        y -= row_h

    y -= 0.018
    ax.text(0, y, "Entregables obligatorios: estado de visualizacion en el tablero", fontsize=11.5, weight="bold", transform=ax.transAxes)
    y -= row_h * 1.15
    for title, status, note in DELIVERABLES:
        ax.add_patch(Rectangle((0.00, y), 0.36, row_h, transform=ax.transAxes, facecolor="#ffffff", edgecolor="#e2e8f0", linewidth=0.6))
        ax.add_patch(Rectangle((0.36, y), 0.12, row_h, transform=ax.transAxes, facecolor="#ffffff", edgecolor="#e2e8f0", linewidth=0.6))
        ax.add_patch(Rectangle((0.48, y), 0.50, row_h, transform=ax.transAxes, facecolor="#ffffff", edgecolor="#e2e8f0", linewidth=0.6))
        ax.text(0.008, y + row_h / 2, title, va="center", fontsize=8.2, transform=ax.transAxes)
        ax.text(0.37, y + row_h / 2, status, va="center", fontsize=8.2, weight="bold", color=STATUS_COLOR[status], transform=ax.transAxes)
        ax.text(0.49, y + row_h / 2, note, va="center", fontsize=8.0, color="#334155", transform=ax.transAxes)
        y -= row_h

    ax.text(0.62, 0.935, f"Cubierto: {counts['Cubierto']}   Parcial: {counts['Parcial']}   Pendiente: {counts['Pendiente']}", fontsize=13, weight="bold", color="#0f172a", transform=ax.transAxes)
    ax.text(0.62, 0.908, "Criterio: 'cubierto' exige un grafico o dato operativo en el tablero; 'parcial' indica proxy o relacion sin atribucion; 'pendiente' requiere nueva fuente o metodologia.", fontsize=8.6, color="#475569", transform=ax.transAxes)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return counts


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    metadata_output = Path(args.metadata_output).resolve()
    network_path = output_dir / "advanced_teleconnection_network_latest.png"
    coverage_path = output_dir / "advanced_module_coverage_latest.png"

    plot_network(network_path)
    counts = plot_coverage(coverage_path)

    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "source": "Local scientific coverage audit",
        "networkImage": "/public/maps/advanced_teleconnection_network_latest.png",
        "coverageImage": "/public/maps/advanced_module_coverage_latest.png",
        "connectionCount": len(CONNECTIONS),
        "deliverableCount": len(DELIVERABLES),
        "coverageCounts": counts,
        "limitations": [
            "El grafico muestra cobertura del tablero, no valida por si mismo causalidad ni habilidad predictiva.",
            "MJO, IOD, A-SAM, SACZ, bloqueos, hidrologia y S2S requieren nuevas fuentes y validacion antes de usarse operacionalmente.",
            "Las conexiones parciales no deben interpretarse como pronostico de precipitacion o crecida.",
        ],
    }
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Auditoria avanzada generada: {metadata_output}")


if __name__ == "__main__":
    main()
