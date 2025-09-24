@echo off
echo Creating virtual environment...
python -m venv manager-ai-env

echo Activating environment...
call manager-ai-env\Scripts\activate

echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing required libraries...
pip install -r requirements.txt

echo Setup complete. You can now run your project using:
echo.
echo   manager-ai-env\Scripts\activate
echo   python your_script.py
pause
