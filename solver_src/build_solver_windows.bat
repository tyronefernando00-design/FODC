@echo off
REM Build the standalone FODC Solver (FODC_Solver.exe) on Windows (64-bit Python 3.10+ from python.org).
REM Usage:  cd solver_src  &&  build_solver_windows.bat
setlocal
cd /d "%~dp0"
if "%PYTHON%"=="" set PYTHON=py -3
%PYTHON% -m venv .build_venv || goto :fail
call .build_venv\Scripts\activate.bat
python -m pip install --upgrade pip || goto :fail
python -m pip install -r requirements.txt pyinstaller || goto :fail
python -m PyInstaller --noconfirm --clean fodc_engine.spec || goto :fail
if not exist ..\bin mkdir ..\bin
if exist ..\bin\_internal rmdir /S /Q ..\bin\_internal
REM FODC_Solver.exe and its _internal folder, side by side
xcopy /E /I /Y /Q dist\FODC_Solver ..\bin || goto :fail
python collect_licenses.py .. || goto :fail
echo Built ..\bin\FODC_Solver.exe ; running self-test...
..\bin\FODC_Solver.exe --version
..\bin\FODC_Solver.exe --self-test || goto :fail
exit /b 0
:fail
echo BUILD FAILED
exit /b 1
