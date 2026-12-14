#!/usr/bin/env python3
"""Incrusta el logo de la Municipalidad de Resistencia en las imagenes del tablero.

Recorre public/maps/*.png y *.gif y agrega el logo (assets/logo_municipalidad.png, el mismo de la app
de Alertas) en una franja blanca nueva al pie de la imagen, alineado a la derecha: no tapa mapas, escalas
ni notas. Asi el logo viaja con la imagen cuando se comparte, se descarga o se ve a pantalla completa.

Es idempotente: cada imagen marcada (PNG: texto «logo_municipio»; GIF: comentario) no se vuelve a marcar,
porque los productos de la corrida anterior se conservan cuando un paso falla.
Las figuras oficiales de terceros (p. ej. la figura de TSM de la CPC) se dejan sin logo, para no atribuirse
un producto ajeno.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageSequence
from PIL.PngImagePlugin import PngInfo

ROOT = Path(__file__).resolve().parents[1]
LOGO = ROOT / "assets" / "logo_municipalidad.png"
MARK = "logo_municipio"
# Figuras oficiales de terceros que se publican tal cual (sin logo propio).
SKIP = {"cv_enso_sst_cpc_latest.gif"}


def logo_strip(width: int) -> Image.Image:
    """Franja blanca del ancho de la imagen con el logo a la derecha."""
    logo = Image.open(LOGO).convert("RGBA")
    lw = int(min(max(width * 0.14, 110), 260))
    lh = round(logo.height * lw / logo.width)
    logo = logo.resize((lw, lh), Image.LANCZOS)
    pad = max(4, round(lh * 0.10))
    strip = Image.new("RGBA", (width, lh + 2 * pad), (255, 255, 255, 255))
    ImageDraw.Draw(strip).line((0, 0, width, 0), fill=(0, 0, 0, 28), width=1)
    strip.alpha_composite(logo, (width - lw - 2 * pad, pad))
    return strip


def with_logo(rgba: Image.Image, strip: Image.Image) -> Image.Image:
    out = Image.new("RGBA", (rgba.width, rgba.height + strip.height), (255, 255, 255, 255))
    out.alpha_composite(rgba, (0, 0))
    out.alpha_composite(strip, (0, rgba.height))
    return out


def stamp_png(path: Path) -> bool:
    im = Image.open(path)
    if im.info.get(MARK) == "1":
        return False
    rgba = im.convert("RGBA")
    out = with_logo(rgba, logo_strip(rgba.width)).convert("RGB")
    meta = PngInfo()
    meta.add_text(MARK, "1")
    tmp = path.with_name(path.name + ".tmp")
    out.save(tmp, format="PNG", pnginfo=meta)
    os.replace(tmp, path)
    return True


def stamp_gif(path: Path) -> bool:
    im = Image.open(path)
    comment = im.info.get("comment", b"")
    if isinstance(comment, bytes) and MARK.encode() in comment:
        return False
    frames, durations = [], []
    strip = None
    for fr in ImageSequence.Iterator(im):
        rgba = fr.convert("RGBA")
        if strip is None:
            strip = logo_strip(rgba.width)
        rgba = with_logo(rgba, strip)
        frames.append(rgba.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
        durations.append(fr.info.get("duration", im.info.get("duration", 500)))
    tmp = path.with_name(path.name + ".tmp")
    frames[0].save(tmp, format="GIF", save_all=True, append_images=frames[1:], duration=durations,
                   loop=im.info.get("loop", 0), disposal=1, optimize=False, comment=MARK.encode())
    os.replace(tmp, path)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps-dir", default=str(ROOT / "public" / "maps"))
    a = ap.parse_args()
    maps = Path(a.maps_dir)
    if not LOGO.exists():
        print(f"No se encontro el logo: {LOGO}")
        return 1
    done = kept = errors = 0
    for p in sorted(list(maps.glob("*.png")) + list(maps.glob("*.gif"))):
        if p.name in SKIP:
            continue
        try:
            changed = stamp_gif(p) if p.suffix.lower() == ".gif" else stamp_png(p)
        except Exception as exc:  # una imagen danada no frena al resto
            errors += 1
            print(f"No se pudo agregar el logo a {p.name}: {exc}")
            continue
        done += changed
        kept += not changed
    print(f"Logo Municipalidad de Resistencia: {done} imagen(es) marcadas, {kept} ya tenian logo, {errors} con error.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
