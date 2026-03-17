@echo off
echo Installing required packages...
pip install -r requirements.txt

echo Starting the Facial Recognition Attendance System...
python app.py

pause