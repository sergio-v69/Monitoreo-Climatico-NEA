@echo off
setlocal

set "ROOT=%~dp0"
set "PORT=8766"
set "URL=http://localhost:%PORT%/local/vp200_argentina_diario.html"
set "PYTHON_CMD="

netstat -ano | findstr /R /C:":%PORT% .*LISTENING" >nul 2>nul
if not errorlevel 1 (
  echo El servidor VP200 ya esta levantado.
  echo %URL%
  start "" "%URL%"
  exit /b 0
)

set "PYTHON_ARGS="
if exist "%ROOT%.venv\Scripts\python.exe" (
  set "PYTHON_CMD=%ROOT%.venv\Scripts\python.exe"
) else (
  where py >nul 2>nul
  if not errorlevel 1 (
    set "PYTHON_CMD=py"
    set "PYTHON_ARGS=-3"
  )
)

if "%PYTHON_CMD%"=="" (
  where python >nul 2>nul
  if not errorlevel 1 set "PYTHON_CMD=python"
)

if "%PYTHON_CMD%"=="" (
  echo No se encontro Python. Instala Python o crea la carpeta .venv del proyecto.
  pause
  exit /b 1
)

echo Levantando servidor VP200 Argentina en puerto %PORT%...
rem La ruta del proyecto tiene espacios: /D fija la carpeta y "call" evita que cmd /k quite las comillas.
start "VP200 Argentina servidor local" /D "%ROOT%." cmd /k call "%PYTHON_CMD%" %PYTHON_ARGS% scripts\local_dashboard_server.py %PORT%

timeout /t 4 /nobreak >nul

netstat -ano | findstr /R /C:":%PORT% .*LISTENING" >nul 2>nul
if errorlevel 1 (
  echo No se pudo confirmar automaticamente que el servidor haya iniciado.
  echo Si se abrio una ventana llamada "VP200 Argentina servidor local", espera unos segundos y recarga:
  echo %URL%
) else (
  echo Servidor levantado correctamente.
)

start "" "%URL%"
exit /b 0
