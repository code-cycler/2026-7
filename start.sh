#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# 若尚无 dist 构建产物，且本机存在 npm，则自动构建一次
if [ ! -f "dist/index.html" ]; then
  if command -v npm >/dev/null 2>&1; then
    echo "未检测到 dist/ 构建产物，正在自动执行构建..."
    npm install && npm run build
  else
    echo "[错误] 未找到 dist/index.html，且本机未安装 npm。"
    echo "请下载已构建版本，或安装 Node.js 后执行 npm install && npm run build。"
    exit 1
  fi
fi

# 优先使用零依赖 Python 3 启动器（支持终端二维码、自动自签 HTTPS、Termux 识别）
if command -v python3 >/dev/null 2>&1; then
  exec python3 scripts/serve.py "$@"
elif command -v node >/dev/null 2>&1; then
  exec node scripts/serve.mjs "$@"
else
  echo "[错误] 需要本机自带 Python 3 或 Node.js 才能启动本地服务。"
  exit 1
fi
