@echo off
title EduTerm AI — Reviewer Hub
cd /d "%~dp0"
where pythonw >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    start "" pythonw "%~dp0EduTerm_Launcher.py"
) else (
    python "%~dp0EduTerm_Launcher.py"
)
