# Monitoreo Climático NEA – Argentina

Tablero meteorológico y climático ordenado de lo macro a lo puntual:

- **Macro:** red avanzada de teleconexiones, ENOS/SAM y matriz compuesta de acoplamientos, módulo ENOS · IOD · MJO · SAM · SIS.
- **Medio:** Sudamérica (potencial de velocidad 200 hPa, agua precipitable, chorro 300 hPa, transporte de humedad, ríos atmosféricos).
- **Micro:** Chaco y Resistencia (SALLJ-SACZ, NEA, origen de la humedad, trayectorias, frentes, corte vertical y pronóstico puntual).

## Dos versiones, un solo código

| | PC (Windows) | GitHub |
|---|---|---|
| Arranque | `levantar_servidor_vp200.bat` → http://localhost:8766/local/vp200_argentina_diario.html | GitHub Pages del repositorio |
| Corrida | Botón «Correr modelo» o tarea programada → `actualizar_diario.ps1` | Todos los días 09:47 (hora Argentina) o «Run workflow» en Actions |
| Pasos del modelo | `scripts/run_pipeline.py` | `scripts/run_pipeline.py` |

Toda modificación de scripts o del HTML vale para las dos versiones. En la PC, `sincronizar_github.bat` (doble clic) sube los cambios locales y baja los de GitHub; requiere Git para Windows. Los productos (`public/`), cachés (`work/`) y logs no se versionan: se generan en cada corrida.

## Anomalía VP200 con ERA5 (opcional)

Requiere credenciales del Copernicus CDS. En la PC: archivo `%USERPROFILE%\.cdsapirc`. En GitHub: secretos `CDSAPI_URL` y `CDSAPI_KEY` del repositorio. Sin credenciales el paso queda como «omitido» y el resto del tablero se publica igual.

## Fuentes

ECMWF Open Data, NOAA GFS, Open-Meteo, NOAA CPC/PSL, BoM, CIMA (SIS). Ver `INFORME_METODOLOGICO.md`.
