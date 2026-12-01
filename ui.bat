@echo off
py -m uvicorn ui.app:app --reload --port 8000 %*
