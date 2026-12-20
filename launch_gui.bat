@echo off
setlocal
cd /d "%~dp0"

echo =====================================================================
echo       Satellite Super-Resolution Model Inspector (Sen2Venus)
echo =====================================================================
echo Working Directory: %CD%
echo.

:: 1. Check if Python is available in PATH
where python >nul 2>&1
if not errorlevel 1 goto python_found

echo [ERROR] Python was not found in your system PATH.
echo.
echo Please install Python 3.10+ from https://www.python.org/
echo and ensure "Add Python to PATH" is checked during installation.
echo.
pause
exit /b 1

:python_found
python --version
echo.

:: 2. Check for required libraries
echo Verifying required Python packages...
python -c "import sr_core; print('[OK] All required dependencies verified.')"
if not errorlevel 1 goto deps_ok

echo.
echo [ERROR] One or more required packages are missing from the current Python environment.
echo.
echo The application requires:
echo   - PyTorch
echo   - Rasterio
echo   - NumPy
echo   - Pandas
echo   - Matplotlib
echo   - Pillow
echo   - Scikit-Learn
echo   - Scikit-Image
echo.
echo You can install missing dependencies by opening a terminal and running:
echo   pip install -r requirements.txt
echo.
pause
exit /b 1

:deps_ok
echo.

:: 3. Check for trained model weights
if exist "best_sen2venus_SO2_10m_to_5m.pth" goto weights_ok

echo [ERROR] Model checkpoint 'best_sen2venus_SO2_10m_to_5m.pth' was not found in:
echo   %CD%
echo Please make sure the trained checkpoint is kept in this folder.
echo.
pause
exit /b 1

:weights_ok

:: 4. Check for validation dataset pairs manifest
if exist "SO2_training_pairs\pairs.csv" goto manifest_ok
if exist "pairs.csv" goto manifest_ok

echo [ERROR] Dataset manifest 'SO2_training_pairs\pairs.csv' was not found in:
echo   %CD%
echo Please ensure the dataset pairs folder is in place.
echo.
pause
exit /b 1

:manifest_ok

:: 5. Launch the GUI
echo Launching GUI application...
python gui_app.py
if errorlevel 1 (
    echo.
    echo [NOTICE] Application closed with return code %ERRORLEVEL%.
    pause
)
