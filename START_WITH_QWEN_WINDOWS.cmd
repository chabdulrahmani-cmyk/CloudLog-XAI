@echo off
cd /d "%~dp0"
where py >nul 2>&1
if %errorlevel% equ 0 (
    py -3.12 run_project.py --qwen
) else (
    python run_project.py --qwen
)
if errorlevel 1 (
    echo.
    echo Startup failed. Check the instructions in README.md.
    pause
)

