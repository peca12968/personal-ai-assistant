@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -c "import PIL, pypdf, tzdata; assert PIL.__version__ == '13.0.0' and pypdf.__version__ == '6.21.4' and tzdata.__version__ == '2026.6'" >nul 2>&1
if errorlevel 1 (
    ".venv\Scripts\python.exe" -m pip install --only-binary=:all: -r requirements.txt
    if errorlevel 1 goto failed
)
if "%~1"=="" goto html
if /I "%~1"=="--classic" goto classic
".venv\Scripts\python.exe" -m scripts.daily_chat %*
goto check
:classic
".venv\Scripts\python.exe" -m scripts.daily_chat
goto check
:html
if exist "..\personal-ai-assistant-web\Open-Desktop.ps1" (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "..\personal-ai-assistant-web\Open-Desktop.ps1"
    goto check
)
".venv\Scripts\python.exe" -m assistant.html_chat
:check
if errorlevel 1 goto failed
exit /b 0
:failed
echo Assistant failed to start. Check Python and the local model runtime.
pause
exit /b 1
