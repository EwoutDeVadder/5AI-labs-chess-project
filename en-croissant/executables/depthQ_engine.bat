@echo off
rem Go to the project root (two folders up) and use the Python of the project .venv.
cd /d "%~dp0..\.."
".venv\Scripts\python.exe" -u -m fiveaichess.engines.depthQ_engine
