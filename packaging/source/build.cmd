@echo off
setlocal
set VSLANG=1033
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
set PATH=%VCToolsInstallDir%bin\Hostx64\x64;%PATH%;C:\Program Files\Git\usr\bin
"C:\Program Files\Git\bin\bash.exe" ./build.sh
exit /b %errorlevel%
