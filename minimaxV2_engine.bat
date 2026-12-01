@echo off
rem Minimax, now with Heuristic Evaluationfunction.
rem -u: uitvoer niet bufferen, anders wacht de GUI op "uciok" en "bestmove".
"%~dp0.venv\Scripts\python.exe" -u -m fiveaichess.engines.minimaxV2_engine