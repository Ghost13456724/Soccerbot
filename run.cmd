@echo off
rem Keeps the bot's page running on this PC: started at sign-in (Startup shortcut + scheduled task), restarts the bot a minute after any crash.
cd /d "%~dp0"
:again
netstat -ano | findstr /r /c:":8000 .*LISTENING" >nul && exit /b
echo %date% %time% starting >> serve.log
python bot.py serve >> serve.log 2>&1
timeout /t 60 /nobreak >nul
goto again
