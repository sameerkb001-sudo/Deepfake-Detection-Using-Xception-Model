@echo off
echo Starting Backend...
cd /d "C:\Users\91701\OneDrive\Desktop\Deepfake-Detection-main\backend"
echo Directory changed to backend
call "..\venv\Scripts\activate.bat"
echo Virtual environment activated
python main.py
echo If you see this line, main.py finished or crashed.
pause
