@echo off
cd /d "%~dp0..\.."
python.exe -u -m fiveaichess.engines.kingsafety_engine
