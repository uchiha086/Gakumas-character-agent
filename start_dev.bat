@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY=python"
where python >nul 2>&1
if errorlevel 1 if exist "E:\Anaconda\python.exe" set "PY=E:\Anaconda\python.exe"

"%PY%" "%~dp0scripts\launch_dev.py"
if errorlevel 1 pause
