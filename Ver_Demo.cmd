@echo off
cd /d "%~dp0"
set "ZTF_OUTPUT=demo\candidato_%RANDOM%_%RANDOM%.png"
"%~dp0..\..\.venv\Scripts\python.exe" proyecto.py inferir --run vit_base_seed42 --fits "zg-20261116T175039Z-1-001\zg\new_real_zg.fits" --row 0 --output "%ZTF_OUTPUT%"
if errorlevel 1 goto end
start "" "%ZTF_OUTPUT%"
:end
pause
