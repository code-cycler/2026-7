@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist "dist\index.html" (
  where npm >nul 2>nul
  if %errorlevel%==0 (
    echo 未检测到 dist 构建产物，正在自动构建...
    call npm install && call npm run build
    if errorlevel 1 (
      echo [错误] 构建失败。
      pause
      exit /b 1
    )
  ) else (
    echo [错误] 未找到 dist\index.html，且未检测到 npm。
    echo 请下载含 dist 目录的完整包，或安装 Node.js 后运行 npm install ^&^& npm run build。
    pause
    exit /b 1
  )
)

where py >nul 2>nul
if %errorlevel%==0 (
  py -3 scripts\serve.py %*
  goto :end
)

where python >nul 2>nul
if %errorlevel%==0 (
  python scripts\serve.py %*
  goto :end
)

where node >nul 2>nul
if %errorlevel%==0 (
  node scripts\serve.mjs %*
  goto :end
)

echo [错误] 未检测到 Python 3 或 Node.js，请先安装其中一个后再双击启动。
pause
exit /b 1

:end
if errorlevel 1 pause
