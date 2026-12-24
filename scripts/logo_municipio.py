"""Logo flotante de la Municipalidad de Resistencia en las figuras del tablero.

Se engancha a matplotlib (Figure.savefig) mediante scripts/_hooks/sitecustomize.py, que run_pipeline.py
pone en PYTHONPATH para todos los pasos. En cada figura ubica el logo (assets/logo_municipalidad.png, el
mismo de la app de Alertas) DENTRO del panel principal, sobre una placa blanca con borde y sombra para un
efecto flotante. Vale para PNG y para cada cuadro de los GIF.

Ubicacion: la fijada en POSICIONES (revisada imagen por imagen) o, si la imagen no figura, la esquina del
panel principal con menos detalle (texto, curvas, contornos), medido sobre la figura ya dibujada; a igual detalle se prefiere arriba a la derecha del panel. Nunca el
centro de un mapa. En las animaciones se decide con el primer cuadro
y se mantiene fija.

Para desactivarlo: variable de entorno LOGO_MUNICIPIO=0.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGO = ROOT / "assets" / "logo_municipalidad.png"
LABEL = "logo_municipio"
WIDTH_FRACTION = 0.17      # ancho de la placa respecto del panel
MIN_W_IN, MAX_W_IN = 0.9, 2.1  # limites del ancho de la placa (pulgadas)
BORDER = (21, 128, 61, 255)    # verde institucional del logo
CORNERS = ("arriba-derecha", "arriba-izquierda", "abajo-derecha", "abajo-izquierda")
# Ubicacion fijada a mano por imagen (nombre del archivo de salida), tras revisarlas una por una:
#   una esquina del panel ("arriba-derecha", ...), "grilla" (busca el hueco mas vacio dentro del panel,
#   util en paneles de texto) o (x, y): esquina superior derecha de la placa en fraccion de la figura.
POSICIONES: dict[str, object] = {
    # Revision imagen por imagen (corridas del 16/12/2026). El resto usa la esquina del panel con menos detalle.
    "compound_risk_matrix_latest.png": "grilla",          # "Nivel: ..." ocupa arriba a la derecha; hueco a la derecha de los textos
    "cv_sam_latest.png": "grilla",                         # el pronostico GEFS sube por arriba a la derecha; hueco bajo la leyenda
    "teleconnection_source_inventory_latest.png": (0.965, 0.30),  # zona en blanco abajo a la derecha, fuera de la tabla
    # el texto de esta figura se sale del borde derecho (la imagen final es mas ancha que la figura):
    # x > 1 ubica la placa en la zona en blanco a la derecha de la tabla de conexiones
    "advanced_module_coverage_latest.png": (1.19, 0.85),
    "corte_vertical_resistencia_latest.png": (0.965, 0.985),       # junto a la barra de colores, fuera del corte
}
# Las esquinas del contenido de la figura caian sobre rotulos de ejes: desactivadas.
FIGURE_CORNERS = False


@lru_cache(maxsize=1)
def badge_rgba():
    """Placa RGBA (numpy) con sombra, borde y logo, dibujada una sola vez."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    logo = Image.open(LOGO).convert("RGBA")
    lw = 560
    lh = round(logo.height * lw / logo.width)
    logo = logo.resize((lw, lh), Image.LANCZOS)
    pad, radius, border = 34, 38, 6
    shadow_off, blur = 16, 18
    bw, bh = lw + 2 * pad, lh + 2 * pad
    W, H = bw + shadow_off + 2 * blur, bh + shadow_off + 2 * blur
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        (blur + shadow_off, blur + shadow_off, blur + shadow_off + bw, blur + shadow_off + bh),
        radius=radius, fill=(0, 0, 0, 120))
    canvas = Image.alpha_composite(canvas, shadow.filter(ImageFilter.GaussianBlur(blur / 2)))
    card = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(card).rounded_rectangle((blur, blur, blur + bw, blur + bh), radius=radius,
                                           fill=(255, 255, 255, 245), outline=BORDER, width=border)
    canvas = Image.alpha_composite(canvas, card)
    canvas.alpha_composite(logo, (blur + pad, blur + pad))
    return np.asarray(canvas)


_STICKY: dict = {}


def _main_axes(fig):
    best, best_area = None, 0.0
    for ax in fig.axes:
        if not ax.get_visible() or ax.get_label() == LABEL or getattr(ax, "_colorbar", None) is not None:
            continue
        try:
            ax.apply_aspect()
        except Exception:
            pass
        pos = ax.get_position()
        if pos.width <= 0 or pos.height <= 0:
            continue
        fw, fh = fig.get_size_inches()
        ratio = (pos.width * fw) / (pos.height * fh)
        if ratio > 8 or ratio < 1 / 8:  # barras de color y tiras
            continue
        area = pos.width * pos.height
        if area > best_area:
            best, best_area = ax, area
    return best


def _size(fig, target) -> tuple[float, float, float, float]:
    """Ancho, alto y margenes (fraccion de figura) de la placa para el panel dado."""
    img = badge_rgba()
    pos = target.get_position()
    fw, fh = fig.get_size_inches()
    w_in = min(max(pos.width * fw * WIDTH_FRACTION, MIN_W_IN), MAX_W_IN, pos.width * fw * 0.35)
    h_in = w_in * img.shape[0] / img.shape[1]
    margin_in = min(pos.width * fw, pos.height * fh) * 0.02
    return w_in / fw, h_in / fh, margin_in / fw, margin_in / fh


def _geometry(fig, target, corner: str):
    """Rectangulo (x, y, w, h) en fraccion de figura para la placa en una esquina del panel."""
    pos = target.get_position()
    w, h, mx, my = _size(fig, target)
    x = pos.x1 - w - mx if corner.endswith("derecha") else pos.x0 + mx
    y = pos.y1 - h - my if corner.startswith("arriba") else pos.y0 + my
    return x, y, w, h


def _candidates(fig, target, nx: int = 9, ny: int = 7):
    """Posiciones en grilla dentro del panel (solo para imagenes marcadas "grilla" en POSICIONES)."""
    pos = target.get_position()
    w, h, mx, my = _size(fig, target)
    x_lo, x_hi = pos.x0 + mx, pos.x1 - w - mx
    y_lo, y_hi = pos.y0 + my, pos.y1 - h - my
    if x_hi < x_lo or y_hi < y_lo:
        return [_geometry(fig, target, "arriba-derecha")]
    xs = [x_hi - (x_hi - x_lo) * i / (nx - 1) for i in range(nx)]   # de derecha a izquierda
    ys = [y_hi - (y_hi - y_lo) * j / (ny - 1) for j in range(ny)]   # de arriba hacia abajo
    return [(x, y, w, h) for y in ys for x in xs]


def _corner_candidates(fig, target):
    """Esquinas del panel principal (y, si FIGURE_CORNERS, del contenido de la figura), en orden de
    preferencia. Nunca el centro de un mapa."""
    w, h, mx, my = _size(fig, target)
    cands = [_geometry(fig, target, c) for c in CORNERS]
    if not FIGURE_CORNERS:
        return cands
    try:
        renderer = fig.canvas.get_renderer()
        bb = fig.get_tightbbox(renderer)           # contenido real (lo que queda tras bbox_inches="tight")
        fw, fh = fig.get_size_inches()
        x0, y0, x1, y1 = max(bb.x0 / fw, 0), max(bb.y0 / fh, 0), min(bb.x1 / fw, 1), min(bb.y1 / fh, 1)
        for c in CORNERS:
            x = x1 - w - mx if c.endswith("derecha") else x0 + mx
            y = y1 - h - my if c.startswith("arriba") else y0 + my
            cands.append((x, y, w, h))
    except Exception:
        pass
    return cands


def _edge_map(fig):
    import numpy as np

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype("float32")
    gray = buf @ np.array([0.299, 0.587, 0.114], dtype="float32")
    gx = np.abs(np.diff(gray, axis=1))[:-1, :]
    gy = np.abs(np.diff(gray, axis=0))[:, :-1]
    return (np.hypot(gx, gy) > 18).astype("float32")  # trazos: texto (tambien claro), curvas, contornos, bordes


def _score(edges, rect) -> float:
    """Detalle bajo la placa: la celda mas cargada pesa mas que el promedio (una sola linea de texto cuenta)."""
    H, W = edges.shape
    x, y, w, h = rect
    x0 = int(max(0, (x - w * 0.06) * W)); x1 = int(min(W - 1, (x + w * 1.06) * W))
    y0 = int(max(0, (1 - y - h * 1.10) * H)); y1 = int(min(H - 1, (1 - y + h * 0.10) * H))
    patch = edges[y0:y1, x0:x1]
    if patch.size == 0:
        return 1.0
    ph, pw = patch.shape
    cells = [patch[i * ph // 4:(i + 1) * ph // 4, k * pw // 6:(k + 1) * pw // 6].mean()
             for i in range(4) for k in range(6) if ph >= 4 and pw >= 6]
    worst = max(cells) if cells else float(patch.mean())
    return 0.6 * worst + 0.4 * float(patch.mean())


def _output_name(args, kwargs) -> str | None:
    target = args[0] if args else kwargs.get("fname")
    if isinstance(target, (str, os.PathLike)):
        # varios scripts guardan primero en un temporal (p. ej. cv_sam_latest.tmp.png) y luego renombran
        return Path(target).name.replace(".tmp", "")
    return None


def add_logo(fig, output_name: str | None = None) -> None:
    if any(ax.get_label() == LABEL for ax in fig.axes):
        return
    target = _main_axes(fig)
    if target is None:
        return
    rect = getattr(fig, "_logo_rect", None)
    corner = POSICIONES.get(output_name) if output_name else None
    # Animaciones que crean una figura por cuadro: mismo diseno -> misma ubicacion que el primer cuadro.
    pos = target.get_position()
    layout = (tuple(round(v, 2) for v in fig.get_size_inches()), tuple(round(v, 3) for v in pos.bounds), output_name)
    if rect is None and corner is None and layout in _STICKY:
        rect = _STICKY[layout]
    if rect is None and corner in CORNERS:
        rect = _geometry(fig, target, corner)
    if rect is None:
        if isinstance(corner, tuple) and len(corner) == 2:
            # posicion explicita: esquina superior derecha de la placa en fraccion de figura
            w, h, _, _ = _size(fig, target)
            rect = (corner[0] - w, corner[1] - h, w, h)
        else:
            cands = _candidates(fig, target) if corner == "grilla" else _corner_candidates(fig, target)
            try:
                edges = _edge_map(fig)
                if corner == "grilla":
                    pos = target.get_position()
                    def key(r):
                        dx = (pos.x1 - (r[0] + r[2])) / max(pos.width, 1e-6)
                        dy = (pos.y1 - (r[1] + r[3])) / max(pos.height, 1e-6)
                        return _score(edges, r) + 0.015 * (dx + dy)
                    rect = min(cands, key=key)
                else:
                    # a igual detalle gana el orden de preferencia (arriba a la derecha del panel primero)
                    rect = min(enumerate(cands), key=lambda ic: _score(edges, ic[1]) + 0.004 * ic[0])[1]
            except Exception:
                rect = cands[0]
    fig._logo_rect = rect
    _STICKY[layout] = rect
    x, y, w, h = rect
    lax = fig.add_axes((x, y, w, h), label=LABEL, zorder=1000)
    lax.imshow(badge_rgba(), interpolation="antialiased")
    lax.set_axis_off()
    lax.patch.set_alpha(0)


def install() -> None:
    if os.environ.get("LOGO_MUNICIPIO", "1") == "0" or not LOGO.exists():
        return
    import matplotlib.figure as mfig

    if getattr(mfig.Figure.savefig, "_logo_municipio", False):
        return
    original = mfig.Figure.savefig

    def savefig(self, *args, **kwargs):
        try:
            add_logo(self, _output_name(args, kwargs))
        except Exception as exc:  # el logo nunca debe impedir guardar la figura
            print(f"Aviso: no se pudo agregar el logo de la Municipalidad: {exc}")
        return original(self, *args, **kwargs)

    savefig._logo_municipio = True
    mfig.Figure.savefig = savefig
