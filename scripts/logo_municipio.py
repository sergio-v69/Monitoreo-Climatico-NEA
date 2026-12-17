"""Logo flotante de la Municipalidad de Resistencia en las figuras del tablero.

Se engancha a matplotlib (Figure.savefig) mediante scripts/_hooks/sitecustomize.py, que run_pipeline.py
pone en PYTHONPATH para todos los pasos. En cada figura ubica el logo (assets/logo_municipalidad.png, el
mismo de la app de Alertas) DENTRO del panel principal, sobre una placa blanca con borde y sombra para un
efecto flotante. Vale para PNG y para cada cuadro de los GIF.

Esquina: la de POSICIONES (revisada imagen por imagen) o, si la imagen no figura, la esquina del panel con
menos detalle (texto, curvas, contornos), medida sobre la figura ya dibujada; a igual detalle se prefiere
arriba a la derecha. En las animaciones se decide con el primer cuadro y se mantiene fija.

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
# Preferencia a igual detalle (se suma al puntaje: menor es mejor).
CORNER_BIAS = {"arriba-derecha": 0.00, "arriba-izquierda": 0.06, "abajo-derecha": 0.08, "abajo-izquierda": 0.10}
# Esquina fijada a mano por imagen (nombre del archivo de salida), tras revisarlas una por una.
POSICIONES: dict[str, str] = {}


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


def _geometry(fig, target, corner: str):
    """Rectangulo (x, y, w, h) en fraccion de figura para la placa en una esquina del panel."""
    img = badge_rgba()
    pos = target.get_position()
    fw, fh = fig.get_size_inches()
    w_in = min(max(pos.width * fw * WIDTH_FRACTION, MIN_W_IN), MAX_W_IN, pos.width * fw * 0.35)
    h_in = w_in * img.shape[0] / img.shape[1]
    margin_in = min(pos.width * fw, pos.height * fh) * 0.02
    w, h = w_in / fw, h_in / fh
    mx, my = margin_in / fw, margin_in / fh
    x = pos.x1 - w - mx if corner.endswith("derecha") else pos.x0 + mx
    y = pos.y1 - h - my if corner.startswith("arriba") else pos.y0 + my
    return x, y, w, h


def _busyness(fig, rects: dict[str, tuple[float, float, float, float]]) -> dict[str, float]:
    """Detalle visual (bordes) bajo cada rectangulo candidato, sobre la figura dibujada."""
    import numpy as np

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype("float32")
    gray = buf @ np.array([0.299, 0.587, 0.114], dtype="float32")
    H, W = gray.shape
    gx = np.abs(np.diff(gray, axis=1))[:-1, :]
    gy = np.abs(np.diff(gray, axis=0))[:, :-1]
    edges = (np.hypot(gx, gy) > 40).astype("float32")  # trazos nitidos: texto, curvas, contornos, bordes
    scores = {}
    for corner, (x, y, w, h) in rects.items():
        # agranda un poco el area para no quedar pegado a un rotulo
        x0 = int(max(0, (x - w * 0.08) * W)); x1 = int(min(W - 1, (x + w * 1.08) * W))
        y0 = int(max(0, (1 - y - h * 1.08) * H)); y1 = int(min(H - 1, (1 - y + h * 0.08) * H))
        patch = edges[y0:y1, x0:x1]
        scores[corner] = float(patch.mean()) if patch.size else 1.0
    return scores


def _output_name(args, kwargs) -> str | None:
    target = args[0] if args else kwargs.get("fname")
    if isinstance(target, (str, os.PathLike)):
        return Path(target).name
    return None


def add_logo(fig, output_name: str | None = None) -> None:
    if any(ax.get_label() == LABEL for ax in fig.axes):
        return
    target = _main_axes(fig)
    if target is None:
        return
    corner = getattr(fig, "_logo_corner", None) or (POSICIONES.get(output_name) if output_name else None)
    if corner not in CORNERS:
        rects = {c: _geometry(fig, target, c) for c in CORNERS}
        try:
            scores = _busyness(fig, rects)
            corner = min(CORNERS, key=lambda c: scores[c] + CORNER_BIAS[c] * 0.1)
        except Exception:
            corner = CORNERS[0]
    fig._logo_corner = corner
    x, y, w, h = _geometry(fig, target, corner)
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
