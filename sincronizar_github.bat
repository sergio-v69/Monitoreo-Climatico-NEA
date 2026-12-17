@echo off
setlocal
rem Sincroniza esta carpeta con github.com/sergio-v69/Monitoreo-Climatico-NEA:
rem sube los cambios de la PC y baja los de GitHub. Solo viaja el codigo (ver .gitignore).
cd /d "%~dp0"

where git >nul 2>nul
if errorlevel 1 (
  echo No se encontro Git. Instala Git para Windows desde https://git-scm.com/download/win
  echo y volve a ejecutar este archivo.
  pause
  exit /b 1
)

if not exist ".git" (
  echo Primera vez: enlazando esta carpeta con el repositorio de GitHub...
  git init -b main || goto :error
  git remote add origin https://github.com/sergio-v69/Monitoreo-Climatico-NEA.git || goto :error
  git fetch origin main || goto :error
  rem GitHub es la version de referencia: la carpeta toma el codigo de GitHub.
  rem Antes se guarda una copia de los archivos de la PC que difieren, por si habia cambios propios.
  git reset origin/main || goto :error
  if not exist "_respaldo_sync" mkdir "_respaldo_sync"
  git diff --binary > "_respaldo_sync\diferencias_pc_antes_de_enlazar.patch"
  git reset --hard origin/main || goto :error
  echo Las diferencias que tenia la PC quedaron en _respaldo_sync\diferencias_pc_antes_de_enlazar.patch
)

git config user.name >nul 2>nul || git config user.name "sergio-v69"
git config user.email >nul 2>nul || git config user.email "67662112+sergio-v69@users.noreply.github.com"

git add -A
git diff --cached --quiet
if errorlevel 1 git commit -m "Cambios desde la PC (%date% %time%)" || goto :error

rem Si GitHub y la PC cambiaron el mismo archivo, git se detiene y avisa en lugar de pisar uno con otro.
git pull --rebase origin main || goto :error
git push -u origin main || goto :error

echo.
echo Listo: la carpeta y GitHub tienen el mismo codigo.
pause
exit /b 0

:error
echo.
echo Hubo un problema al sincronizar. Revisa el mensaje de arriba.
pause
exit /b 1
