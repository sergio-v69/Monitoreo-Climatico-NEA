@echo off
setlocal

set "ROOT=%~dp0"
set "LOGDIR=%ROOT%logs"

if not exist "%LOGDIR%" mkdir "%LOGDIR%"

echo Actualizando graficos VP200 Argentina...
echo Proyecto: %ROOT%
echo.

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%ROOT%actualizar_diario.ps1" -OpenDataSource google
set "EXITCODE=%ERRORLEVEL%"

if "%EXITCODE%"=="0" (
  echo.
  echo Actualizacion finalizada correctamente.
) else (
  echo.
  echo La actualizacion termino con error. Codigo: %EXITCODE%
  echo Revisa la carpeta:
  echo %LOGDIR%
)

exit /b %EXITCODE%
