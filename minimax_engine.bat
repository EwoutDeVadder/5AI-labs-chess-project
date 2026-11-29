@echo off
rem Start Minimax-engine with Python from .venv (used in En Croissant).
rem -u: uitvoer niet bufferen, anders wacht de GUI op "uciok" en "bestmove".
"%~dp0.venv\Scripts\python.exe" -u -m fiveaichess.engines.minimax_engine