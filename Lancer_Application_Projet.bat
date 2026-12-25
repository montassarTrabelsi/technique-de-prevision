@echo off
setlocal
set "ROOT=%~dp0Transport_Delay_Livrable_3"
if not defined ANACONDA_HOME set "ANACONDA_HOME=%USERPROFILE%\anaconda3"
set "PYTHON=%ANACONDA_HOME%\python.exe"
set "APP=%ROOT%\app\streamlit_app.py"

if not exist "%PYTHON%" (
  echo Python Anaconda not found: "%PYTHON%"
  echo Set ANACONDA_HOME to your Anaconda installation folder.
  pause
  exit /b 1
)
if not exist "%APP%" (
  echo Application not found: "%APP%"
  pause
  exit /b 1
)

pushd "%ROOT%"
"%PYTHON%" -B -m streamlit run "%APP%" --server.address 127.0.0.1 --server.port 8504
set "RESULT=%ERRORLEVEL%"
popd
if not "%RESULT%"=="0" pause
exit /b %RESULT%
