@echo off
setlocal
set VSLANG=1033
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
set VSLANG=1033
set PATH=%VCToolsInstallDir%bin\Hostx64\x64;%PATH%;C:\Program Files\Git\usr\bin
"C:\Program Files\Git\bin\bash.exe" ./install.sh
if errorlevel 1 exit /b 1
copy /y sdk\bin\*.lib sdk\lib\
cd av-19.1.0
..\avbuild\Scripts\python.exe setup.py --ffmpeg-dir=%~dp0sdk build_ext -j 10 bdist_wheel
exit /b %errorlevel%
