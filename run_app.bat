@echo off
REM FakeShield AI - Startup Script
REM Adds the Microsoft Store Python scripts to PATH and launches the app

echo ================================================
echo   FakeShield AI - Startup
echo ================================================
echo.

REM Add user Python scripts to PATH
set "PYPATH=%LOCALAPPDATA%\Packages\PythonSoftwareFoundation.Python.3.13_qbz5n2kfra8p0\LocalCache\local-packages\Python313\Scripts"
set "PATH=%PATH%;%PYPATH%"

REM Check if models are trained
if not exist "models\all_models.pkl" (
    echo [INFO] Training ML models first...
    python train_model.py
    echo.
)

echo [INFO] Launching FakeShield AI...
echo [INFO] Open http://localhost:8501 in your browser.
echo.
streamlit run app.py

pause
