# 📁 项目目录结构设计（v2 · Python 主导）

> **核心定位**：本项目是 **Python 主导** 的 ML 项目（用 TensorFlow/Keras 训练模型），Web 子项目仅作为 **数据标注 + 调试可视化 + Demo** 的辅助工具。

---

## 一、整体架构

```
┌────────────────────────────────────────────────────────┐
│             MathAI-LaTeX (Python 主导)                 │
│                                                         │
│  ┌──────────────┐    ┌──────────────┐   ┌────────────┐│
│  │ 数据处理     │    │ 模型训练     │   │ 模型推理   ││
│  │ (datasets)   │ -> │ (training)   │ ->│ (inference)││
│  └──────────────┘    └──────────────┘   └────────────┘│
│         │                                       │      │
│         │           ┌──────────────┐            │      │
│         └────────-> │ 训练产物      │ <----------┘      │
│                     │ (outputs/)   │                   │
│                     │  - ckpt/     │                   │
│                     │  - logs/     │                   │
│                     │  - exports/  │                   │
│                     └──────────────┘                   │
│                            │                            │
│                            ▼                            │
│  ┌──────────────────────────────────────────────────┐  │
│  │              web/ (Web 子项目)                   │  │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐       │  │
│  │  │ 前端     │  │ 后端     │  │ 静态资源  │       │  │
│  │  │ (React)  │<─>│ (FastAPI)│<─>│ (模型文件)│       │  │
│  │  └──────────┘  └──────────┘  └──────────┘       │  │
│  │  数据标注工具  模型服务       Demo 模型           │  │
│  └──────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────┘
```

---

## 二、完整目录树

```
MathAI-LaTeX/
│
├── src/                                     # 【Python 源代码】
│   └── math_formula_recognition/            # 主 Python 包
│       ├── __init__.py
│       ├── config.py                        # 全局配置（路径、超参）
│       │
│       ├── data/                            # ── 数据层 ──
│       │   ├── __init__.py
│       │   ├── datasets/                    # 数据集加载器
│       │   │   ├── __init__.py
│       │   │   ├── base.py                  #   基类
│       │   │   ├── mnist.py                 #   Phase 1
│       │   │   ├── crohme.py                #   Phase 2
│       │   │   ├── hasyv2.py
│       │   │   └── im2latex.py              #   Phase 4
│       │   ├── preprocessing/               # 图像预处理
│       │   │   ├── __init__.py
│       │   │   ├── normalize.py
│       │   │   ├── binarize.py
│       │   │   ├── resize.py
│       │   │   └── canvas_to_tensor.py
│       │   └── augmentation/                # 数据增强
│       │       ├── __init__.py
│       │       ├── transforms.py
│       │       └── pipeline.py
│       │
│       ├── models/                          # ── 模型定义 ──
│       │   ├── __init__.py
│       │   ├── cnn_classifier.py            #   Phase 1/2: 单符号分类
│       │   ├── segmenter.py                 #   Phase 3: 符号分割
│       │   ├── im2latex/                    #   Phase 4: 端到端
│       │   │   ├── __init__.py
│       │   │   ├── encoder.py               #     CNN Encoder
│       │   │   ├── decoder.py               #     LSTM/Transformer Decoder
│       │   │   ├── attention.py             #     Attention 机制
│       │   │   └── model.py                 #     完整模型组装
│       │   └── layers/                      # 自定义层
│       │       ├── __init__.py
│       │       └── custom_layers.py
│       │
│       ├── training/                        # ── 训练 ──
│       │   ├── __init__.py
│       │   ├── trainer.py                   #   通用训练循环
│       │   ├── callbacks.py                 #   自定义 Keras Callback
│       │   ├── losses.py                    #   自定义损失函数
│       │   └── optimizers.py                #   学习率调度
│       │
│       ├── inference/                       # ── 推理 ──
│       │   ├── __init__.py
│       │   ├── predictor.py                 #   模型加载 + 预测
│       │   ├── latex_decoder.py             #   Token 序列 → LaTeX
│       │   └── postprocess.py               #   后处理（纠错、补全）
│       │
│       ├── evaluation/                      # ── 评估 ──
│       │   ├── __init__.py
│       │   ├── metrics.py                   #   CER, WER, 表达式准确率
│       │   └── visualizer.py                #   可视化（混淆矩阵等）
│       │
│       ├── export/                          # ── 模型导出 ──
│       │   ├── __init__.py
│       │   ├── saved_model.py               #   SavedModel 格式
│       │   ├── tfjs_converter.py            #   转 TF.js（给前端 Demo）
│       │   └── onnx_converter.py            #   转 ONNX（可选）
│       │
│       ├── utils/                           # ── 工具 ──
│       │   ├── __init__.py
│       │   ├── io.py                        #   文件 IO
│       │   ├── geometry.py                  #   几何运算
│       │   ├── logger.py                    #   日志
│       │   └── seed.py                      #   随机种子
│       │
│       └── cli.py                           # CLI 入口（train/predict/export）
│
├── scripts/                                 # 【独立脚本】
│   ├── download_data.py                     # 下载数据集
│   ├── prepare_dataset.py                   # 数据预处理
│   ├── train.py                             # 训练入口（包装 cli）
│   ├── evaluate.py                          # 评估
│   └── export_tfjs.py                       # 导出 TF.js 模型
│
├── configs/                                 # 【YAML 配置】
│   ├── base.yaml                            # 基础配置
│   ├── mnist.yaml                           # Phase 1
│   ├── symbols.yaml                         # Phase 2
│   ├── im2latex.yaml                        # Phase 4
│   └── paths.yaml                           # 路径配置
│
├── notebooks/                               # 【Jupyter 探索】
│   ├── 01_eda_mnist.ipynb                   #   数据探索
│   ├── 02_baseline_cnn.ipynb                #   基线模型
│   ├── 03_data_augmentation.ipynb           #   增强实验
│   ├── 04_im2latex_research.ipynb           #   论文复现
│   └── 05_error_analysis.ipynb              #   错误分析
│
├── data/                                    # 【数据集 .gitignore】
│   ├── raw/                                 # 原始数据
│   │   ├── mnist/
│   │   ├── crohme/
│   │   ├── hasyv2/
│   │   └── im2latex-100k/
│   ├── processed/                           # 预处理后（tfrecord / npz）
│   ├── augmented/                           # 增强后
│   ├── annotations/                         # Web 标注数据
│   │   ├── images/                          #   标注图片
│   │   └── labels.json                      #   标签
│   └── samples/                             # 测试样例
│
├── outputs/                                 # 【训练产物 .gitignore】
│   ├── checkpoints/                         # 模型检查点
│   │   ├── mnist/
│   │   ├── symbols/
│   │   └── im2latex/
│   ├── logs/                                # 训练日志
│   │   ├── tensorboard/
│   │   └── mlflow/                          # 可选
│   ├── exports/                             # 导出产物
│   │   ├── saved_model/
│   │   └── tfjs/                            #   给 Web 用
│   └── predictions/                         # 推理样例
│
├── tests/                                   # 【测试】
│   ├── __init__.py
│   ├── conftest.py
│   ├── unit/                                # 单元测试
│   │   ├── test_preprocessing.py
│   │   ├── test_datasets.py
│   │   ├── test_models.py
│   │   └── test_inference.py
│   ├── integration/                         # 集成测试
│   │   ├── test_training_pipeline.py
│   │   └── test_export.py
│   └── fixtures/                            # 测试夹具
│       ├── images/
│       └── labels/
│
├── web/                                     # 【Web 子项目】
│   ├── backend/                             # ── FastAPI 后端 ──
│   │   ├── app/
│   │   │   ├── __init__.py
│   │   │   ├── main.py                      #   FastAPI 入口
│   │   │   ├── core/
│   │   │   │   ├── __init__.py
│   │   │   │   ├── config.py                #     配置
│   │   │   │   ├── model_loader.py          #     模型加载（懒加载）
│   │   │   │   └── logging.py
│   │   │   ├── api/                         #   API 路由
│   │   │   │   ├── __init__.py
│   │   │   │   ├── predict.py               #     /api/predict
│   │   │   │   ├── annotate.py              #     /api/annotate
│   │   │   │   ├── dataset.py               #     /api/dataset
│   │   │   │   └── health.py                #     /api/health
│   │   │   ├── schemas/                     #   Pydantic 模型
│   │   │   │   ├── __init__.py
│   │   │   │   ├── predict.py
│   │   │   │   └── annotate.py
│   │   │   └── services/                    #   业务逻辑
│   │   │       ├── __init__.py
│   │   │       ├── prediction_service.py    #     调用模型
│   │   │       └── annotation_service.py    #     保存标注
│   │   ├── tests/
│   │   │   └── test_api.py
│   │   ├── pyproject.toml
│   │   ├── requirements.txt
│   │   ├── .env.example
│   │   └── README.md
│   │
│   └── frontend/                            # ── Vite + React 前端 ──
│       ├── public/
│       │   └── models/                      #   TF.js 模型（从 outputs 拷贝）
│       ├── src/
│       │   ├── main.tsx
│       │   ├── App.tsx
│       │   ├── components/
│       │   │   ├── canvas/                  #   画板
│       │   │   │   ├── DrawingCanvas.tsx
│       │   │   │   └── index.ts
│       │   │   ├── annotation/              #   标注工具
│       │   │   │   ├── LabelInput.tsx
│       │   │   │   └── index.ts
│       │   │   ├── debug/                   #   调试可视化
│       │   │   │   ├── PredictionView.tsx   #     识别结果
│       │   │   │   ├── BoundingBoxView.tsx  #     分割框
│       │   │   │   └── HeatmapView.tsx      #     注意力热图
│       │   │   ├── latex/                   #   LaTeX 渲染
│       │   │   │   └── LaTeXRenderer.tsx
│       │   │   └── ui/                      #   通用 UI
│       │   ├── pages/
│       │   │   ├── HomePage.tsx             #     主页：画 + 识别
│       │   │   ├── AnnotatePage.tsx         #     标注页
│       │   │   ├── DebugPage.tsx            #     调试页
│       │   │   └── DatasetPage.tsx          #     数据浏览
│       │   ├── api/                         #   API 客户端
│       │   │   ├── client.ts
│       │   │   ├── predict.ts
│       │   │   └── annotate.ts
│       │   ├── hooks/
│       │   ├── store/                       #   Zustand
│       │   ├── types/
│       │   ├── utils/
│       │   └── styles/
│       ├── package.json
│       ├── tsconfig.json
│       ├── vite.config.ts
│       ├── tailwind.config.js
│       ├── index.html
│       └── README.md
│
├── docs/                                    # 【文档】
│   ├── development-plan.md                  # ⭐ 总开发计划
│   ├── PROJECT-STRUCTURE.md                 # ⭐ 目录结构（本文件）
│   ├── architecture.md                      # 架构设计
│   ├── data-pipeline.md                     # 数据管线
│   ├── training-guide.md                    # 训练指南
│   ├── web-frontend-guide.md                # 前端使用指南
│   └── api.md                               # Web API 文档
│
├── pyproject.toml                           # 【Python 项目配置】
├── requirements.txt                         # 运行时依赖
├── requirements-dev.txt                     # 开发依赖
├── Makefile                                 # 便捷命令
├── .gitignore
├── .gitattributes
├── .editorconfig
├── .pre-commit-config.yaml                  # pre-commit 钩子
├── README.md
└── LICENSE
```

---

## 三、各部分职责

### 🐍 Python 主项目（`src/math_formula_recognition/`）

| 模块 | 职责 | 关键文件 |
|------|------|---------|
| `data/` | 数据加载、预处理、增强 | `crohme.py`、`transforms.py` |
| `models/` | 模型架构定义 | `cnn_classifier.py`、`im2latex/model.py` |
| `training/` | 训练逻辑 | `trainer.py`（Keras `model.fit` 封装） |
| `inference/` | 推理逻辑 | `predictor.py`、`latex_decoder.py` |
| `evaluation/` | 评估指标 | `metrics.py` |
| `export/` | 模型导出 | `tfjs_converter.py` |
| `cli.py` | 命令行入口 | `python -m math_formula_recognition train` |

### 🌐 Web 后端（`web/backend/`）

**职责**：
1. 加载 Python 训练好的模型
2. 暴露 REST API 给前端
3. 接收前端标注数据，保存到 `data/annotations/`
4. 提供 `/docs`（FastAPI 自动生成 API 文档）

**关键 API**：
```
POST /api/predict          # 识别手写公式
POST /api/annotate         # 保存标注
GET  /api/dataset/samples  # 拉取训练样本
GET  /api/health           # 健康检查
```

### 🎨 Web 前端（`web/frontend/`）

**职责**（核心：辅助工具，不是主项目）：
1. **数据标注**：用户画公式 → 输入 LaTeX 标签 → POST 到后端
2. **调试可视化**：上传图片 → 看模型预测、bbox、attention
3. **离线 Demo**（可选）：用 TF.js 在浏览器跑小模型

**关键页面**：
- `HomePage`：画板 + 实时识别
- `AnnotatePage`：批量标注工具
- `DebugPage`：查看模型中间结果

---

## 四、关键技术决策

### 1. Python 包管理：`uv`（推荐）或 `poetry`

```toml
# pyproject.toml (使用 uv)
[project]
name = "math-formula-recognition"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "tensorflow>=2.15",
    "numpy>=1.24",
    "opencv-python>=4.8",
    "Pillow>=10.0",
    "pyyaml>=6.0",
    "pydantic>=2.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.4",
    "ruff>=0.1",
    "mypy>=1.7",
    "jupyter>=1.0",
    "pre-commit>=3.5",
]

[project.scripts]
mfr = "math_formula_recognition.cli:main"
```

```bash
# 安装
uv sync

# 训练
uv run mfr train --config configs/symbols.yaml

# 启动 Web 后端
uv run --project web/backend uvicorn app.main:app --reload
```

### 2. 配置管理：YAML + Hydra 风格

```yaml
# configs/symbols.yaml
model:
  name: cnn_classifier
  num_classes: 50
  input_shape: [64, 64, 1]

training:
  batch_size: 128
  epochs: 50
  learning_rate: 0.001
  optimizer: adam

data:
  dataset: crohme
  augmentation: true
  train_path: data/processed/symbols/train
  val_path: data/processed/symbols/val

output:
  checkpoint_dir: outputs/checkpoints/symbols
  log_dir: outputs/logs/symbols
```

### 3. 数据标注回流

```
┌──────────┐   POST /api/annotate   ┌──────────┐  write   ┌──────────┐
│ Web 前端 │ ────────────────────> │ FastAPI  │ ───────> │ data/    │
│ (标注)   │   {image, label}       │ 后端     │          │annotatns│
└──────────┘                        └──────────┘          └──────────┘
                                                                 │
                                                                 │ read
                                                                 ▼
                                                          ┌──────────┐
                                                          │ Python   │
                                                          │ 训练脚本 │
                                                          └──────────┘
```

这样：
- 你自己画 100 个公式标注 → 立刻成为训练数据
- 无需手动整理数据集

### 4. 模型推理路径

**主路径**：前端 → FastAPI 后端 → Python 模型（**准确度高**）

**辅助路径**（可选，Phase 4 之后）：前端 → TF.js 浏览器推理（**速度快，离线**）

```bash
# 训练完成后，把模型转 TF.js
uv run python scripts/export_tfjs.py \
  --model outputs/checkpoints/symbols/best.h5 \
  --output web/frontend/public/models/symbols/
```

---

## 五、Makefile 便捷命令

```makefile
# Makefile
.PHONY: install train web-backend web-frontend test clean

install:
	uv sync
	cd web/backend && uv sync
	cd web/frontend && npm install

train-mnist:
	uv run mfr train --config configs/mnist.yaml

train-symbols:
	uv run mfr train --config configs/symbols.yaml

predict:
	uv run mfr predict --model outputs/checkpoints/symbols/best.h5 --input data/samples/test.png

web-backend:
	cd web/backend && uv run uvicorn app.main:app --reload --port 8000

web-frontend:
	cd web/frontend && npm run dev

export-tfjs:
	uv run python scripts/export_tfjs.py

test:
	uv run pytest tests/

clean:
	rm -rf outputs/checkpoints/* outputs/logs/*
	find . -type d -name __pycache__ -exec rm -rf {} +
```

---

## 六、与开发计划 Phase 对应

| Phase | Python 端 | Web 端 |
|-------|---------|--------|
| **Phase 0** | 项目骨架、`pyproject.toml`、`config.py` | 最小 FastAPI + Vite |
| **Phase 1** | `models/cnn_classifier.py`、`training/trainer.py` | `HomePage` 接通 `/api/predict` |
| **Phase 2** | `data/datasets/crohme.py`、多分类训练 | `DebugPage` 显示分类结果 |
| **Phase 3** | `models/segmenter.py`、`inference/formulaParser.py` | `BoundingBoxView` 可视化分割 |
| **Phase 4** | `models/im2latex/`、端到端训练 | TF.js 集成、Demo 优化 |
| **Phase 5** | 文档、CI/CD | UI 完善、部署 |

---

## 七、`.gitignore` 关键项

```gitignore
# Python
__pycache__/
*.py[cod]
.pytest_cache/
.mypy_cache/
.ruff_cache/
.venv/
venv/
*.egg-info/

# 数据与产物
data/raw/
data/processed/
data/augmented/
outputs/

# 模型权重（太大）
*.h5
*.keras
*.pb
*.bin
!web/frontend/public/models/**/*.json  # 只忽略 .bin

# Web
web/frontend/node_modules/
web/frontend/dist/
web/backend/__pycache__/

# 系统
.DS_Store
.idea/
.vscode/*
!.vscode/settings.json

# 环境
.env
.env.local
```

---

## 八、立即开始（更新版）

```bash
# 1. Python 项目初始化
uv init --package math-formula-recognition
cd math-formula-recognition
uv add tensorflow numpy opencv-python pillow pyyaml pydantic

# 2. 创建包目录
mkdir -p src/math_formula_recognition/{data,models,training,inference,utils}
mkdir -p configs scripts notebooks tests

# 3. Web 后端初始化
mkdir -p web/backend/app/{api,core,schemas,services}
cd web/backend
uv init
uv add fastapi uvicorn python-multipart pillow

# 4. Web 前端初始化
cd ../frontend
npm create vite@latest . -- --template react-ts
npm install
```

---

## 九、目录设计原则（与 v1 保持一致）

1. **关注点分离**：`data/` / `models/` / `training/` / `inference/` 严格分开
2. **核心算法可测试**：每个模块都有对应的 `tests/unit/`
3. **配置外部化**：超参全部走 YAML，不硬编码
4. **产物隔离**：`outputs/` 和 `data/` 都 gitignore
5. **Web 是辅助**：主项目是 Python，Web 是数据/调试工具

---

## 十、相比 v1 的变化

| 方面 | v1（错误） | v2（当前） |
|------|----------|----------|
| 主语言 | TypeScript | **Python** |
| 训练位置 | 浏览器（TF.js） | **本地（TF Python）** |
| 推理位置 | 浏览器 | **服务端（FastAPI）** |
| Web 角色 | 主项目 | **辅助工具** |
| 包管理 | npm | **uv / poetry** |
| 包结构 | `src/components/` | **`src/math_formula_recognition/`** |
| 文档 | docs/ | docs/（结构相同） |

---

**核心原则**：Python 训模型 → 导出 → Web 加载（用 TF.js 部署或后端调用）。
