@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "TFHOME=%USERPROFILE%\anaconda3\envs\tf_native"
set "PATH=%TFHOME%\Library\bin;%PATH%"
set "PYTHONUTF8=1"
"%TFHOME%\python.exe" -u run_pipeline.py judge
pause
endlocal
