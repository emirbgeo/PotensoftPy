@echo off
REM Build PotensoftPy.exe on Windows.  Run from the repository root:  packaging\build_exe.bat
REM Needs Python 3.10 to 3.13 (64 bit) on PATH.
setlocal
cd /d "%~dp0\.."
if not exist .venv (
    python -m venv .venv || goto :error
)
call .venv\Scripts\activate.bat || goto :error
python -m pip install --upgrade pip || goto :error
python -m pip install -r requirements.txt pyinstaller || goto :error
pyinstaller packaging\PotensoftPy.spec --noconfirm --clean || goto :error
echo.
echo Self test of the built program:
start /wait "" dist\PotensoftPy\PotensoftPy.exe --selftest
type "%TEMP%\potensoftpy_selftest.log"
echo.
echo Done.  Run dist\PotensoftPy\PotensoftPy.exe  (copy the whole dist\PotensoftPy folder to install it elsewhere)
goto :eof
:error
echo Build failed with error %errorlevel%.
exit /b %errorlevel%
