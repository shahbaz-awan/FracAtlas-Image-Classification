@echo off
setlocal
set ANACONDA_PATH=C:\Users\shahb\anaconda3
set PYTHON_EXE=%ANACONDA_PATH%\python.exe
cd /d d:\LAB_TASK14
"%PYTHON_EXE%" train_pytorch.py
pause
