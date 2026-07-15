@echo off
rem 설치 마법사 더블클릭 실행용 (Windows)
rem 탐색기에서 이 파일을 더블클릭하면 명령 창이 열리고 마법사가 시작됩니다.
chcp 65001 >nul
cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel%==0 (
  py -3 setup_wizard.py
  goto end
)

where python >nul 2>nul
if %errorlevel%==0 (
  python setup_wizard.py
  goto end
)

echo python 을 찾을 수 없습니다. https://www.python.org/ 에서 설치 후 다시 실행하세요.

:end
echo.
pause
