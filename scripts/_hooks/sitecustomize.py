# Cargado automaticamente por Python cuando run_pipeline.py pone scripts/_hooks en PYTHONPATH.
# Agrega el logo flotante de la Municipalidad de Resistencia a todas las figuras (ver scripts/logo_municipio.py).
try:
    import sys
    from pathlib import Path

    _scripts = Path(__file__).resolve().parents[1]
    if str(_scripts) not in sys.path:
        sys.path.append(str(_scripts))
    import logo_municipio

    logo_municipio.install()
except Exception as _exc:  # nunca impedir que corra un paso
    print(f"Aviso: logo de la Municipalidad desactivado: {_exc}")
