@echo off
rem Demo en vivo con doble clic (Windows). Uso: demo_vivo.bat [nombre de la toma] [opciones extra, p. ej. --asio]
rem Deja lo tocado y el reporte en demo_vivo\<toma>. Ver docs\DEMO.md.
setlocal
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo No encuentro .venv\Scripts\python.exe. Este archivo debe estar en la carpeta scripts del proyecto.
    pause
    exit /b 1
)
if not exist "demo\minueto.mid" (
    echo Falta demo\minueto.mid: copia ahi el MIDI de la partitura.
    pause
    exit /b 1
)

echo Teclados y salidas de audio:
".venv\Scripts\python.exe" scripts\demo_vivo.py --listar
echo.

set "TOMA=%~1"
if "%TOMA%"=="" set /p "TOMA=Nombre de la toma (Enter = prueba): "
if "%TOMA%"=="" set "TOMA=prueba"
if exist "demo_vivo\%TOMA%\tocado.mid" (
    echo Ya existe demo_vivo\%TOMA%. Si sigues, se reemplaza. Cierra esta ventana para cancelar.
)

echo.
echo 1. Empieza a grabar con el telefono.
echo 2. Vuelve aqui y presiona cualquier tecla: suenan 3 clics de cuenta y entras en el siguiente agudo.
echo 3. Para terminar antes, presiona q en la ventana del asistente.
pause >nul

".venv\Scripts\python.exe" scripts\demo_vivo.py --partitura demo\minueto.mid --bpm 72 --salida "demo_vivo\%TOMA%" %2 %3 %4 %5 %6

echo.
echo Listo. Deten la grabacion del telefono.
echo Lo tocado: demo_vivo\%TOMA%\tocado.mid   Reporte: demo_vivo\%TOMA%\reporte.md
pause
