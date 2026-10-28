@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
set "APP=%ROOT%django_app"
if not exist "%APP%\manage.py" (
  echo NeuroFuse could not find django_app\manage.py
  exit /b 1
)

set "PYTHON_EXE=%PYTHON_EXE%"
if "%PYTHON_EXE%"=="" if exist "%ROOT%.venv-django\Scripts\python.exe" set "PYTHON_EXE=%ROOT%.venv-django\Scripts\python.exe"
if "%PYTHON_EXE%"=="" set "PYTHON_EXE=python"
set "PORT="
for /f "usebackq delims=" %%P in (`powershell -NoProfile -ExecutionPolicy Bypass -Command "$p=8000; while (Get-NetTCPConnection -LocalPort $p -ErrorAction SilentlyContinue) {$p++}; $p"`) do set "PORT=%%P"
if "%PORT%"=="" set "PORT=8000"

set "NEUROFUSE_ENV=local"
set "MRI_DEMO_ENABLED=1"
set "VOICE_DATASET_DIR=%ROOT%voice_features_dataset"
if not exist "%VOICE_DATASET_DIR%" if exist "%ROOT%..\voice_features_dataset" set "VOICE_DATASET_DIR=%ROOT%..\voice_features_dataset"

echo Starting NeuroFuse on http://127.0.0.1:%PORT%
start "NeuroFuse inference worker" /D "%APP%" cmd /k "set NEUROFUSE_ENV=%NEUROFUSE_ENV%&& set MRI_DEMO_ENABLED=%MRI_DEMO_ENABLED%&& set VOICE_DATASET_DIR=%VOICE_DATASET_DIR%&& %PYTHON_EXE% manage.py run_inference_worker"
start "NeuroFuse Django" /D "%APP%" cmd /k "set NEUROFUSE_ENV=%NEUROFUSE_ENV%&& set MRI_DEMO_ENABLED=%MRI_DEMO_ENABLED%&& set VOICE_DATASET_DIR=%VOICE_DATASET_DIR%&& %PYTHON_EXE% manage.py runserver 127.0.0.1:%PORT% --noreload"
echo Worker and Django server launched. Keep both windows open.
echo URL: http://127.0.0.1:%PORT%
endlocal
