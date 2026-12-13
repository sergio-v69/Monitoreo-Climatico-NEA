# VP200 Argentina - informe metodologico

## A. Metodologia

El producto calcula la anomalia del potencial de velocidad en 200 hPa, chi prima, con foco en Argentina. El pronostico se obtiene desde ECMWF Open Data o, para horizontes subestacionales/estacionales, desde Copernicus CDS/C3S seasonal pressure-level data cuando corresponda. La climatologia se construye con ERA5 pressure levels para los mismos dias calendario y horas validas del periodo objetivo, por defecto 1991-2020.

La relacion usada cuando chi no esta disponible directamente es:

```text
nabla^2 chi = div(V)
V = (u, v)
chi' = chi_forecast - mean(chi_climatologia)
```

Para la corrida cientifica final, el calculo de chi requiere `windspharm`/SPHEREPACK, que realiza una descomposicion de Helmholtz mediante armonicos esfericos. El script incluye un solver alternativo solo para pruebas tecnicas, activado explicitamente con `--allow-fallback-solver`.

## B. Disponibilidad real de los datos

ECMWF Open Data publica campos de viento horizontal en niveles de presion, incluyendo `u` y `v` a 200 hPa. En la documentacion y herramienta oficial `ecmwf-opendata` no se toma como supuesto que el potencial de velocidad en 200 hPa este disponible directamente como variable descargable. Por eso el flujo deriva chi desde `u` y `v`.

Producto de pronostico principal:

| Campo | Valor |
|---|---|
| Dataset | ECMWF Open Data real-time forecast |
| Acceso | `ecmwf-opendata` |
| Nivel | 200 hPa |
| Variables descargadas | `u`, `v` |
| Unidades de `u`, `v` | m s-1 |
| Variable derivada | velocity potential, chi |
| Unidades de chi | m2 s-1 |
| Escala de mapa | 10^6 m2 s-1 |
| Dominio | Global de origen; mapas recortados a Sudamerica y Argentina |

Para ERA5, el dataset `reanalysis-era5-pressure-levels` de CDS contiene `u_component_of_wind` y `v_component_of_wind` en 200 hPa. Esos campos se usan para construir la climatologia compatible.

## C. Descarga

Instalacion base con pip:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Instalacion recomendada para produccion cientifica, porque `windspharm` depende de SPHEREPACK:

```powershell
conda create -n vp200-argentina -c conda-forge python=3.11 windspharm cartopy cfgrib eccodes xarray numpy pandas matplotlib scipy shapely netcdf4 cdsapi ecmwf-opendata pyproj pyshp
conda activate vp200-argentina
```

Credenciales CDS necesarias para ERA5:

```text
%USERPROFILE%\.cdsapirc
url: https://cds.climate.copernicus.eu/api
key: TU_UID:TOKEN_CDS
```

Ejecucion diaria estandar:

```powershell
powershell -ExecutionPolicy Bypass -File .\actualizar_diario.ps1
```

Ejecucion manual completa:

```powershell
.\.venv\Scripts\python.exe scripts\velocity_potential_anomaly_argentina.py `
  --forecast-source opendata `
  --init 2026-08-22T00:00:00Z `
  --target-start 2026-08-23 `
  --target-end 2026-08-29 `
  --aggregation weekly `
  --workdir work\ultima_corrida

.\.venv\Scripts\python.exe scripts\update_daily_data.py --run-workdir work\ultima_corrida --site-root .
```

## D. Procesamiento

El script principal `scripts/velocity_potential_anomaly_argentina.py` ejecuta estos pasos:

1. Calcula los lead times disponibles entre la inicializacion y el periodo objetivo.
2. Descarga `u` y `v` en 200 hPa desde ECMWF Open Data o C3S seasonal.
3. Descarga ERA5 para los mismos dias calendario y horas validas del periodo objetivo durante 1991-2020.
4. Abre GRIB con `xarray` y `cfgrib`.
5. Normaliza longitudes de 0-360 a -180-180.
6. Calcula chi para cada tiempo y miembro, antes de promediar el ensemble.
7. Promedia temporalmente el periodo objetivo.
8. Promedia miembros perturbados si el dataset contiene dimension `number`.
9. Interpola la climatologia ERA5 a la grilla del pronostico.
10. Calcula `chi_forecast - chi_climatologia`.
11. Guarda NetCDF, PNG, CSV de estadisticas y metadata JSON.

Validaciones incluidas:

| Control | Implementacion |
|---|---|
| Longitudes ordenadas | `validate_inputs_outputs()` |
| Rango -180 a 180 | `validate_inputs_outputs()` |
| Nivel 200 hPa | filtro `cfgrib` y control de coordenada |
| Valores finitos | `validate_inputs_outputs()` |
| Magnitud razonable | control sobre media en 10^6 m2 s-1 |
| Barra centrada en cero | `TwoSlopeNorm(vcenter=0.0)` |
| Niveles simetricos | `symmetric_levels()` |
| Pais real, no caja | Natural Earth admin_0 countries |

## E. Mapa

El script ejecutable de punta a punta esta en:

```text
scripts/velocity_potential_anomaly_argentina.py
```

Salidas principales:

```text
work/ultima_corrida/velocity_potential_anomaly_200hPa_south_america_context.png
work/ultima_corrida/velocity_potential_anomaly_200hPa_argentina.png
work/ultima_corrida/argentina_velocity_potential_anomaly_stats.csv
work/ultima_corrida/velocity_potential_anomaly_200hpa.nc
work/ultima_corrida/metadata.json
public/data/latest.json
public/maps/
```

El mapa A usa dominio aproximado 180W-20W y 60S-30N para incluir el Pacifico tropical, Sudamerica y la caja Nino 3.4, marcada entre 170W-120W y 5S-5N. El mapa B usa 76W-50W y 58S-20S. Ambos se guardan en PNG a 300 dpi.

## F. Resultados para Argentina

Cuando la corrida completa finaliza, los resultados quedan en:

```text
work/ultima_corrida/argentina_velocity_potential_anomaly_stats.csv
public/data/latest.json
```

Tabla esperada:

| Indicador | Resultado |
|---|---:|
| Anomalia media | Se completa al ejecutar la corrida con ERA5/CDS |
| Minimo | Se completa al ejecutar la corrida con ERA5/CDS |
| Maximo | Se completa al ejecutar la corrida con ERA5/CDS |
| P10 | Se completa al ejecutar la corrida con ERA5/CDS |
| P90 | Se completa al ejecutar la corrida con ERA5/CDS |
| % territorio positivo | Se completa al ejecutar la corrida con ERA5/CDS |
| % territorio negativo | Se completa al ejecutar la corrida con ERA5/CDS |

El proyecto no inventa valores: si faltan credenciales CDS o no hay horizonte de pronostico suficiente, la tabla queda pendiente o la ejecucion falla con una razon explicita.

## G. Interpretacion meteorologica

La interpretacion operativa debe distinguir tres niveles:

1. Lo observado en el campo: signo, magnitud y ubicacion de la anomalia de chi en 200 hPa.
2. La lectura dinamica: anomalias negativas de chi suelen asociarse con divergencia anomalamente reforzada en altura; anomalias positivas, con convergencia anomalamente reforzada.
3. La implicancia meteorologica: posible modulacion de conveccion tropical/subtropical, siempre condicionada por precipitacion prevista, OLR, humedad, viento en niveles bajos y forzantes regionales.

No debe traducirse automaticamente chi negativa o positiva sobre Argentina como ascenso o descenso local. VP200 es un diagnostico de circulacion divergente de gran escala y debe leerse junto con otros campos.

## H. Limitaciones

ECMWF Open Data es un archivo operativo en ventana movil. Al 22 de agosto de 2026, una corrida de medio plazo no cubre todo septiembre de 2026. Para un objetivo mensual completo en septiembre de 2026 debe usarse un producto extendido/subestacional/estacional apropiado, si esta disponible, o limitar el periodo a los pasos existentes.

La climatologia ERA5 1991-2020 es fisicamente consistente para diagnostico, pero para algunos productos subestacionales o estacionales es metodologicamente preferible comparar contra hindcasts/reforecasts del mismo sistema. Esa extension queda contemplada en el diseno, pero no reemplaza automaticamente ERA5.

El modo pip puede no instalar `windspharm` en Windows por su dependencia de SPHEREPACK. Para produccion cientifica se recomienda conda-forge. El fallback del script es solo para pruebas tecnicas y no debe usarse como resultado final sin advertencia metodologica.

La comparacion cualitativa contra ECMWF Open Charts debe hacerse manualmente o con acceso a un producto grafico equivalente disponible para la misma inicializacion, periodo y variable. No se usa una captura como sustituto de los datos procesados.

## I. Fuentes

- ECMWF Open Data: https://www.ecmwf.int/en/forecasts/datasets/open-data
- Paquete oficial `ecmwf-opendata`: https://github.com/ecmwf/ecmwf-opendata
- Copernicus CDS ERA5 pressure levels: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels
- Copernicus Climate Data Store: https://cds.climate.copernicus.eu/
- ECMWF forecasts and datasets: https://www.ecmwf.int/en/forecasts
- Natural Earth admin boundaries: https://www.naturalearthdata.com/
- windspharm documentation: https://ajdawson.github.io/windspharm/
- Cartopy documentation: https://scitools.org.uk/cartopy/docs/latest/
- cfgrib documentation: https://github.com/ecmwf/cfgrib
