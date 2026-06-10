# MathAI-LaTeX

> 手写数学公式识别：画公式 → TensorFlow 模型识别 → 输出 LaTeX。

## 快速开始

### 1. 克隆并创建环境

```bash
git clone <repo-url>
cd MathAI-LaTeX
conda env create -f environment.yml
conda activate mathailatex
```

### 2. 安装主包（开发模式）

```bash
pip install -e .
```

### 3. 启动后端

```bash
make dev-backend
# 浏览器打开 http://localhost:8000/docs
```

### 4. 启动前端（可选）

```bash
cd web/frontend
npm install
npm run dev
# 浏览器打开 http://localhost:5173
```

## 项目结构

```
MathAI-LaTeX/
├── src/math_formula_recognition/   # Python 主包
│   ├── data/                       # 数据加载与预处理
│   ├── models/                     # 模型定义
│   ├── training/                   # 训练逻辑
│   ├── inference/                  # 推理逻辑
│   ├── evaluation/                 # 评估
│   ├── export/                     # 模型导出（TF.js 等）
│   ├── utils/                      # 工具
│   └── config.py                   # 全局配置
├── web/
│   ├── backend/                    # FastAPI 后端
│   └── frontend/                   # Vite + React 前端
├── configs/                        # YAML 训练配置
├── scripts/                        # 独立脚本
├── notebooks/                      # Jupyter 探索
├── data/                           # 数据集
├── outputs/                        # 训练产物
├── tests/                          # 测试
└── docs/                           # 文档
```

## 常用命令

通过 `Makefile` 统一管理：

```bash
make help            # 查看所有命令
make dev-backend     # 启动后端
make dev-frontend    # 启动前端
make test            # 运行测试
make lint            # 代码检查
make format          # 格式化
make clean           # 清理缓存
```

## 配置

后端配置从环境变量读取，模板在 `web/backend/.env.example`：

```bash
cp web/backend/.env.example web/backend/.env
```

可配置项包括：CORS 允许的来源、端口、日志级别、模型路径等。
修改后重启后端生效。

## 技术栈

- **Python**: 3.11 + TensorFlow 2.15+
- **Web 后端**: FastAPI + Uvicorn
- **Web 前端**: Vite + React + TypeScript
- **包管理**: Conda (环境) + pip (依赖)

## 文档

- [docs/OPERATIONS.md](docs/OPERATIONS.md) - **运维文档**（怎么启动、训练、转换、清理数据）⭐
- [docs/development-plan.md](docs/development-plan.md) - 总开发计划
- [docs/PROJECT-STRUCTURE.md](docs/PROJECT-STRUCTURE.md) - 目录结构设计

## 开发路线

详见 [docs/development-plan.md](docs/development-plan.md)。

## 许可证

MIT
