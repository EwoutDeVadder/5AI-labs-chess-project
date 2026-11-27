@echo off
rem Start de Minimax-engine met de Python uit de projectmap\.venv (voor En Croissant)
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" -m fiveaichess.engines.minimax_engine
