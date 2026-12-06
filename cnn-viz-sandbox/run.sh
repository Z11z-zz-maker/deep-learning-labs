#!/usr/bin/env bash
# CNN 可视化沙盒 —— macOS / Linux 启动脚本
set -e

cd "$(dirname "$0")"

PY=python3
if ! command -v $PY >/dev/null 2>&1; then
  PY=python
fi

if [ ! -d ".venv" ]; then
  echo "[1/3] 创建虚拟环境 .venv ..."
  $PY -m venv .venv
else
  echo "[1/3] 已存在 .venv，跳过创建"
fi

# shellcheck disable=SC1091
source .venv/bin/activate

echo "[2/3] 安装依赖 ..."
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo "[3/3] 启动服务： http://localhost:8000  （文档：/docs）"
uvicorn main:app --reload --port 8000