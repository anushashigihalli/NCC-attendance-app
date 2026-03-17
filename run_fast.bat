@echo off
echo Installing required packages with faster options...
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --no-cache-dir -r requirements.txt

echo Starting the Facial Recognition Attendance System...
python app.py

pause