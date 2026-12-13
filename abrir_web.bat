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
  start "" "%ROOT%local\vp200_argentina_diario.html"
  exit /b
)

start "VP200 Argentina servidor local" cmd /k "cd /d ""%ROOT%"" && %PYTHON_CMD% scripts\local_dashboard_server.py %PORT%"
ping 127.0.0.1 -n 3 >nul
start "" "http://localhost:%PORT%/local/vp200_argentina_diario.html"
