$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

$Action = New-ScheduledTaskAction `
  -Execute "powershell.exe" `
  -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$Root\actualizar_diario.ps1`""

$Trigger = New-ScheduledTaskTrigger -Daily -At 8:30am

Register-ScheduledTask `
  -TaskName "VP200 Argentina Diario" `
  -Action $Action `
  -Trigger $Trigger `
  -Description "Actualiza el tablero local de VP200 Argentina" `
  -Force

Write-Host "Tarea diaria instalada: VP200 Argentina Diario"
