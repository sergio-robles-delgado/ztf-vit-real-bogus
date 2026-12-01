@echo off
cd /d "%~dp0"
set "ZTF_PYTHON=%~dp0..\..\.venv\Scripts\python.exe"
if not exist "%ZTF_PYTHON%" (
  echo No se encuentra el entorno virtual local de tarea lara.
  pause
  exit /b 1
)
set "ZTF_RUN=vit_%RANDOM%_%RANDOM%"
echo Nuevo experimento: %ZTF_RUN%
"%ZTF_PYTHON%" -u proyecto.py entrenar --run "%ZTF_RUN%"
if errorlevel 1 goto end
"%ZTF_PYTHON%" -u proyecto.py evaluar --run "%ZTF_RUN%"
:end
pause
