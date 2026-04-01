@echo off
echo ========================================
echo  Indian Traffic Sign Detection - Train
echo ========================================
echo [*] GPU: RTX 3050  Batch:4  ImgSize:320
echo.

py train_gpu.py
pause
