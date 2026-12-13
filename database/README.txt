Esta carpeta guarda la base local persistente y el cache historico.

Archivos principales:

  vp200_local.sqlite
    Base SQLite local. Registra:
    - archivos ERA5 historicos ya descargados;
    - estado de cada archivo historico: downloading / ready;
    - estadisticas diarias publicadas para Argentina.

  era5\
    Cache persistente de GRIB historicos ERA5 200 hPa u/v.

Cuando se aprieta "Correr modelo" en el tablero, el script consulta
vp200_local.sqlite y solo descarga desde CDS los archivos historicos faltantes.
Las corridas nuevas actualizan public\data\latest.json y tambien quedan
guardadas en argentina_daily_stats dentro de la base SQLite.
