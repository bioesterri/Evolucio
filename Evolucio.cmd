@echo off
setlocal
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0windows\launcher.ps1"
if errorlevel 1 (
    echo No s'ha pogut obrir el programa. Extreu tot el ZIP i torna a obrir Evolucio.cmd.
    pause
)
