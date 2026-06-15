@echo off
cd /d C:\Users\LENOVO\OneDrive\Desktop\Vaani
call vaani_env\Scripts\activate
python -m uvicorn backend.main:app --port 8000
pause