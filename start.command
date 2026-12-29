#!/usr/bin/env bash
cd "$(dirname "$0")"
./start.sh "$@"
EXIT_CODE=$?
if [ "$EXIT_CODE" -ne 0 ]; then
  echo ""
  read -r -p "启动失败（退出码 ${EXIT_CODE}），按回车键关闭窗口..." _
fi
