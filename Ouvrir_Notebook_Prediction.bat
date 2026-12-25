@echo off
setlocal
set "ROOT=%~dp0Transport_Delay_Livrable_3"
set "NOTEBOOK_DIR=%ROOT%\notebooks"
if not defined ANACONDA_HOME set "ANACONDA_HOME=%USERPROFILE%\anaconda3"
set "PYTHON=%ANACONDA_HOME%\python.exe"

if not exist "%PYTHON%" (
  echo Python Anaconda not found: "%PYTHON%"
  echo Set ANACONDA_HOME to your Anaconda installation folder.
  pause
  exit /b 1
)
if not exist "%NOTEBOOK_DIR%\." (
  echo Notebook folder not found: "%NOTEBOOK_DIR%"
  pause
  exit /b 1
)

pushd "%NOTEBOOK_DIR%"
"%PYTHON%" -B -m notebook
set "RESULT=%ERRORLEVEL%"
popd
if not "%RESULT%"=="0" pause
exit /b %RESULT%
