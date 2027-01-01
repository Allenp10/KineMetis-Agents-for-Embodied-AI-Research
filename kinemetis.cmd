@echo off
setlocal
pushd "%~dp0" || exit /b 1
".venv\Scripts\python.exe" -I scripts\kinemetis.py %*
set "rc=%errorlevel%"
popd
exit /b %rc%
