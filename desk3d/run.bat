@echo off
setlocal

:: Получаем путь к родительской директории проекта (аналог root)
for %%I in ("%~dp0..") do set "ROOT=%%~fI"

:: Задаем порт по умолчанию, если переменная PORT не установлена
if not defined PORT set "PORT=8002"

:: Запускаем uvicorn через uv с передачей всех дополнительных аргументов (%*)
uv run --project "%ROOT%" --extra web python -m uvicorn --app-dir "%ROOT%" desk3d.app:app --host 127.0.0.1 --port %PORT% %*

pause
