@echo off
setlocal
title Brain Lab - NVIDIA

for %%I in ("%~dp0..") do set "BRAIN_ROOT=%%~fI"
for %%I in ("%BRAIN_ROOT%\..\..") do set "WORKSPACE_CANDIDATE=%%~fI"
if exist "%WORKSPACE_CANDIDATE%\products" (set "WORKSPACE_ROOT=%WORKSPACE_CANDIDATE%") else (set "WORKSPACE_ROOT=%BRAIN_ROOT%")
set "PYTHON_PATH=%WORKSPACE_ROOT%\local\venvs\brain\Scripts\python.exe"
if not exist "%PYTHON_PATH%" (
  echo O ambiente Python do Brain nao foi encontrado em local\venvs\brain.
  exit /b 1
)

set "PYTHONPATH=%BRAIN_ROOT%;%PYTHONPATH%"
pushd "%BRAIN_ROOT%"
"%PYTHON_PATH%" -m lab.terminal %*
set "EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %EXIT_CODE%
