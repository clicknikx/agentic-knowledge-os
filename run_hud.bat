@echo off
cd /d "%~dp0"

echo ===================================================
echo   Starting Agentic Knowledge OS - Visual HUD
echo ===================================================
echo.

if not exist .venv\Scripts\activate.bat goto NO_VENV

call .venv\Scripts\activate.bat
aos hud . --open
goto END

:NO_VENV
echo Error: Virtual environment (.venv) not found.
echo Please run: python -m venv .venv
pause

:END
