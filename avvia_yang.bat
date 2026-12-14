@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo  Script tesi - paragrafo 4.3 (GANEyeDistance di Yang et al.)
echo ============================================================
python --version
if errorlevel 1 (
    echo.
    echo ERRORE: Python non trovato. Reinstallalo da python.org spuntando "Add Python to PATH".
    pause
    exit /b 1
)
echo.
echo Installazione o verifica delle librerie...
python -m pip install --quiet dlib-bin opencv-python numpy pillow matplotlib
if errorlevel 1 (
    echo.
    echo ERRORE durante l'installazione delle librerie. Copia il testo qui sopra e mandalo.
    pause
    exit /b 1
)
echo.
python analizza_occhi_yang.py --senza-pausa
echo.
echo Fine. I risultati sono nella cartella "risultati_yang".
pause
