@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -X utf8 "scripts\replay.py"
if errorlevel 1 echo Recalculation failed
pause
