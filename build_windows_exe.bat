@echo off
REM Build dist\lml\lml.exe with PyInstaller (run from the project root on Windows).
setlocal EnableExtensions

where python >nul 2>&1
if errorlevel 1 (
  echo Python was not found on PATH. Install Python 3.10+ and enable "Add Python to PATH".
  exit /b 1
)

if not exist lml_engine.py (
  echo Run this script from the project root ^(where lml_engine.py lives^).
  exit /b 1
)

python -m pip install -U pyinstaller
if errorlevel 1 exit /b 1

REM Hidden-imports cover sibling modules that PyInstaller may not discover from
REM the late imports inside lml_engine.main().
python -m PyInstaller --noconfirm --clean --onefile --name lml --distpath dist\lml ^
  --hidden-import lml_core ^
  --hidden-import lml_config ^
  --hidden-import lml_dataset_loader ^
  --hidden-import lml_utils ^
  --hidden-import lml_version ^
  lml_engine.py
if errorlevel 1 exit /b 1

REM Frozen builds look for the persona beside the exe, not inside the archive.
copy /Y lml_persona.md dist\lml\lml_persona.md >nul
if errorlevel 1 exit /b 1

echo.
echo Built: dist\lml\lml.exe
echo Persona copied beside the exe. Set LML_PYTHON to a Python that has torch if needed.
endlocal
