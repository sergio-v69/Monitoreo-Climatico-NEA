@echo off
set "ROOT=%~dp0"
set "PORT=8766"
set "PYTHON_CMD="

where py >nul 2>nul
if not errorlevel 1 set "PYTHON_CMD=py -3"

if "%PYTHON_CMD%"=="" (
  where python >nul 2>nul
  if not errorlevel 1 set "PYTHON_CMD=python"
)

if "%PYTHON_CMD%"=="" (
  echo No se encontro Python ni py en PATH.
  pause
  exit /b 1
)

cd /d "%ROOT%"
echo Servidor VP200 Argentina:
echo http://localhost:%PORT%/local/vp200_argentina_diario.html
%PYTHON_CMD% scripts\local_dashboard_server.py %PORT%
pause
