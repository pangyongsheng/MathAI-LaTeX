# MathAI-LaTeX 项目命令
# 用法: make <target>

PYTHON ?= python
PIP ?= pip
CONDA_ENV ?= mathailatex

.PHONY: help install env dev-backend dev-frontend test lint format clean

help:
	@echo "可用命令："
	@echo "  make install       - 安装所有依赖（conda + pip）"
	@echo "  make env           - 用 environment.yml 创建 conda 环境"
	@echo "  make dev-backend   - 启动 FastAPI 后端（开发模式）"
	@echo "  make dev-frontend  - 启动 Vite 前端（开发模式）"
	@echo "  make test          - 运行测试"
	@echo "  make lint          - 代码检查"
	@echo "  make format        - 格式化代码"
	@echo "  make clean         - 清理缓存"

env:
	conda env create -f environment.yml

install:
	conda activate $(CONDA_ENV) && $(PIP) install -e .

dev-backend:
	cd web/backend && uvicorn app.main:app --reload --port 8000

dev-frontend:
	cd web/frontend && npm run dev

test:
	$(PYTHON) -m pytest tests/ -v

lint:
	ruff check src/ tests/ web/

format:
	ruff format src/ tests/ web/

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	rm -rf .mypy_cache build/ dist/ *.egg-info
