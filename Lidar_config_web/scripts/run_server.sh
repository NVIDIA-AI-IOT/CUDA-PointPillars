#!/usr/bin/env bash
# 启动 Lidar Config Web：优先使用 .venv；板上无 ensurepip 时回退到 vendor（离线解压的 wheels）
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${PORT:-8787}"
if [[ -x .venv/bin/python ]] && .venv/bin/python -c 'import fastapi,uvicorn' >/dev/null 2>&1; then
  exec .venv/bin/python -m uvicorn backend.app:app --host 0.0.0.0 --port "$PORT" --workers 1
fi
if [[ -d vendor ]]; then
  exec env PYTHONPATH=vendor python3 -m uvicorn backend.app:app --host 0.0.0.0 --port "$PORT" --workers 1
fi
echo "错误: 既没有可用的 .venv，也没有 vendor 目录" >&2
exit 1
