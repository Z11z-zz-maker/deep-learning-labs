@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv" (
  echo [1/3] 创建虚拟环境 .venv ...
  python -m venv .venv
) else (
  echo [1/3] 已存在 .venv，跳过创建
)

call ".venv\Scripts\activate.bat"

echo [2/3] 安装依赖 ...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo [3/3] 启动服务： http://localhost:8000  （文档：/docs）
uvicorn main:app --reload --port 8000