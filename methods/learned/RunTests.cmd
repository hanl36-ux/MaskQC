@echo off
rem Run the Learned module tests with the project virtual environment, then keep the window open.
set "PY=%~dp0..\..\..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\Desktop\Hackathon\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
cd /d "%~dp0..\.."
echo Python: %PY%
echo Running tests/test_learned*.py ...
echo.
"%PY%" -m unittest discover -s tests -p "test_learned*.py" -v
if errorlevel 1 (
    echo.
    echo SOME TESTS FAILED. See the messages above.
) else (
    echo.
    echo ALL TESTS PASSED.
)
echo.
pause
