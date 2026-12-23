@echo off
cd /d "%~dp0"
python -B toolbox.py gui
if errorlevel 1 pause
