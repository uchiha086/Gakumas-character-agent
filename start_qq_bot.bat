@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================
echo   QQ Bot + Live Debug Console Launcher (P2-P4.5)
echo ============================================================

set "PY="
python -c "import fastapi, uvicorn, aiosqlite" >nul 2>&1
if not errorlevel 1 set "PY=python"
if not defined PY if exist "E:\Anaconda\python.exe" set "PY=E:\Anaconda\python.exe"
if not defined PY goto no_py

set "IS_MOCK=0"
set "IS_HELP=0"
for %%A in (%*) do (
    if /I "%%~A"=="--mock" set "IS_MOCK=1"
    if /I "%%~A"=="--help" set "IS_HELP=1"
    if /I "%%~A"=="-h" set "IS_HELP=1"
)

if "%IS_HELP%"=="1" goto run_help
if "%IS_MOCK%"=="0" if not exist ".env" goto no_env

echo [START] Starting QQ Bot backend and live console using %PY% ...
echo [INFO] Press Ctrl+C or close this window to stop gracefully.
"%PY%" -m backend.qq_bot --open-browser %*
if errorlevel 1 goto run_err
exit /b 0

:run_help
"%PY%" -m backend.qq_bot --help
exit /b %ERRORLEVEL%

:no_py
echo [ERROR] Python environment with fastapi/uvicorn/aiosqlite not found.
echo Run: pip install -e ".[backend,qq,dev]"
pause
exit /b 1

:no_env
echo [ERROR] Missing .env file. Copy .env.example to .env and fill QQ_BOT_APPID / QQ_BOT_SECRET.
echo For model access, use a saved OpenCode Go profile or DEEPSEEK_API_KEY.
echo For offline console demo, run: start_qq_bot.bat --mock
pause
exit /b 1

:run_err
echo.
echo [ERROR] QQ Bot exited with error code %ERRORLEVEL%.
pause
exit /b %ERRORLEVEL%
