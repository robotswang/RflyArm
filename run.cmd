@echo off
setlocal
if not defined ISAACLAB_PATH set "ISAACLAB_PATH=%~dp0..\IsaacLab"
set "PYTHONUTF8=1"
set "PY=%ISAACLAB_PATH%\.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Missing Isaac Lab Python at "%PY%". See docs\windows.md. 1>&2
    exit /b 1
)
"%PY%" "%~dp0run.py" %*
exit /b %ERRORLEVEL%
