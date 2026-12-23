@echo off
setlocal
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "EXT_DIR=%ROOT%\extension"
set "PROFILE_DIR=%ROOT%\data\chrome_ext_profile"

if not exist "%PROFILE_DIR%" mkdir "%PROFILE_DIR%"

set "CHROME="
if exist "%ProgramFiles%\Google\Chrome\Application\chrome.exe" set "CHROME=%ProgramFiles%\Google\Chrome\Application\chrome.exe"
if not defined CHROME if exist "%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe" set "CHROME=%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"
if not defined CHROME if exist "%LocalAppData%\Google\Chrome\Application\chrome.exe" set "CHROME=%LocalAppData%\Google\Chrome\Application\chrome.exe"

if not defined CHROME (
    echo Google Chrome was not found on this PC.
    pause
    exit /b 1
)

REM Check if extension is already installed in this Chrome profile
set "INSTALLED=0"
if exist "%PROFILE_DIR%\Default\Preferences" (
    findstr /i /c:"GAZE 3D" "%PROFILE_DIR%\Default\Preferences" >nul 2>&1 && set "INSTALLED=1"
)

if "%INSTALLED%"=="1" (
    echo GAZE 3D extension is already installed in Chrome! Opening YouTube...
    start "" "%CHROME%" --user-data-dir="%PROFILE_DIR%" --no-first-run --no-default-browser-check "https://www.youtube.com/"
    exit /b 0
)

echo %EXT_DIR%| clip
echo ============================================================
echo   GAZE 3D - First-Time Chrome Setup (One-Time Only)
echo ============================================================
echo Chrome 137+ blocks auto-loading extensions from command line.
echo The extension path has been COPIED to your clipboard:
echo   %EXT_DIR%
echo.
echo In the Chrome window that opens:
echo   1. Turn ON "Developer mode" (top-right toggle)
echo   2. Click "Load unpacked"
echo   3. Press Ctrl+V in the folder bar, press Enter, click Select Folder
echo.
echo After this one-time step, running this .bat will always open
echo Chrome with GAZE 3D already active!
echo ============================================================
start "" "%CHROME%" --user-data-dir="%PROFILE_DIR%" --no-first-run --no-default-browser-check "chrome://extensions" "https://www.youtube.com/"
pause
endlocal
