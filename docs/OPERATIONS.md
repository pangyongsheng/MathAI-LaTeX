# 🛠️ MathAI-LaTeX 运维文档

> 日常操作速查：环境搭建、服务启停、训练流程、模型转换。

---

## 1. 环境搭建（一次性）

### 1.1 创建 conda 环境

```bash
conda env create -f environment.yml
conda activate mathailatex
```

> 环境名固定为 `mathailatex`，Python 3.11。

### 1.2 让 conda 永久激活

```bash
conda init zsh && source ~/.zshrc
```

之后**新终端手动激活一次**：

```bash
conda activate mathailatex
```

### 1.3 装主包（开发模式）

```bash
pip install -e .
```

### 1.4 装 Web 后端依赖

```bash
pip install -r web/backend/requirements.txt
```

### 1.5 装 Web 前端依赖

```bash
cd web/frontend
npm install
cd ../..
```

### 1.6 复制环境变量

```bash
cp web/backend/.env.example web/backend/.env
```

---

## 2. 启动服务

### 2.1 启动后端（FastAPI :8000）

**在 `(mathailatex)` 环境**：

```bash
cd web/backend
uvicorn app.main:app --reload --port 8000
```

- API 文档：http://localhost:8000/docs
- 健康检查：http://localhost:8000/api/health
- `--reload` 改代码自动重启

### 2.2 启动前端（Vite :5173）

**任意终端**（npm 全局可用）：

```bash
cd web/frontend
npm run dev
```

- 主页：http://localhost:5173/
- 标注页：http://localhost:5173/annotate
- 识别页：http://localhost:5173/recognize

### 2.3 同时跑两个服务

开两个终端窗口，一个跑后端，一个跑前端，互不干扰。

---

## 3. 训练模型

### 3.1 训练 MNIST（当前支持的唯一模型）

**在 `(mathailatex)` 环境，项目根目录**：

```bash
PYTHONPATH=src python scripts/train_mnist.py
```

**产物**：

```
outputs/checkpoints/mnist/
├── best.keras            # 验证集最优
└── final.keras           # 最后一轮

outputs/logs/mnist/      # 训练日志
```

**训练参数**（在 `scripts/train_mnist.py` 里改）：
- `batch_size=128`
- `epochs=10`（带 EarlyStopping patience=3）
- `learning_rate=1e-3`
- 数据划分：90% 训练 / 10% 验证

**首次训练**会自动从 Google 下载 MNIST（~11MB）。

### 3.2 训练输出示例

```
Epoch 8/10
val_accuracy: 0.9938
...
test_loss: 0.0223
test_accuracy: 0.9937
✅ 最终模型已保存到: outputs/checkpoints/mnist/final.keras
```

---

## 4. 模型转换（Keras → TF.js）

**4 步走**：

### 4.1 一键部署（推荐）

**重新训练后想立刻用新模型**——一条命令搞定：

```bash
PYTHONPATH=src python scripts/deploy_model.py
```

内部做了 2 步：
1. `scripts/export_savedmodel.py` - 导出 SavedModel
2. `math_formula_recognition.export.tfjs_converter` - 转换成 TF.js

**产物**：

```
web/frontend/public/models/mnist/
├── model.json     # 模型结构
└── weights.bin    # 权重
```

### 4.2 分步执行（调试时用）

**第 1 步**：导出 SavedModel（中间产物）

```bash
PYTHONPATH=src python scripts/export_savedmodel.py
```

**第 2 步**：转 TF.js

```bash
PYTHONPATH=src python -m math_formula_recognition.export.tfjs_converter
```

### 4.3 Vite 自动服务

`public/` 下的文件 Vite 直接当静态资源服务，前端通过 `/models/mnist/model.json` 访问。

### 4.4 浏览器验证

打开 http://localhost:5173/recognize，画数字测试。

---

## 5. 标注数据管理

### 5.1 存储位置

```
data/annotations/
├── images/
│   └── <uuid>.png      # 图片（每条标注一个 UUID，不会覆盖）
└── labels.jsonl        # 元信息（每行一条 JSON）
```

### 5.2 JSONL 格式

```json
{"id": "86e42d0d-9c79-494e-9fed-8611161e79b7", "formula_id": "x-plus-1", "label": "x + 1", "image_path": "data/annotations/images/86e42d0d-9c79-494e-9fed-8611161e79b7.png", "saved_at": "2026-06-10T13:17:39.813391Z"}
```

| 字段 | 含义 |
|------|------|
| `id` | 本条标注 UUID（唯一） |
| `formula_id` | 公式在 `prompts.yaml` 里的 id（可重复） |
| `label` | LaTeX 公式字符串 |
| `image_path` | 图片相对路径 |
| `saved_at` | ISO 时间戳 |

### 5.3 清理重复数据 / 孤儿图片

```bash
PYTHONPATH=src python scripts/clean_annotations.py
```

- 按 `id` 去重（保留最后一条）
- 删 JSONL 引用了但图片不存在的记录
- 删 `images/` 里有但 JSONL 没引用的孤儿

会先列计划，输入 `yes` 确认。

### 5.4 完全清空（重新开始）

```bash
rm -rf data/annotations/images/*
echo "" > data/annotations/labels.jsonl
```

---

## 6. prompts.yaml 管理

文件位置：`web/frontend/public/prompts.yaml`

```yaml
formulas:
  - id: x-squared
    latex: 'x^{2}'
    category: 指数
```

- 改完**不用重启前端**，Vite 自动重载
- 单引号字符串所见即所得（不需要转义反斜杠）
- 双引号需要把 `\` 写成 `\\`

---

## 7. 关键文件位置速查

| 用途 | 路径 |
|------|------|
| 后端入口 | `web/backend/app/main.py` |
| 后端配置 | `web/backend/app/core/config.py` |
| 标注服务 | `web/backend/app/services/annotation_service.py` |
| 前端入口 | `web/frontend/src/App.tsx` |
| 识别页 | `web/frontend/src/pages/RecognizePage.tsx` |
| 标注页 | `web/frontend/src/pages/AnnotatePage.tsx` |
| 画板组件 | `web/frontend/src/components/DrawingCanvas.tsx` |
| LaTeX 渲染 | `web/frontend/src/components/LatexView.tsx` |
| 公式清单 | `web/frontend/public/prompts.yaml` |
| 训练脚本 | `scripts/train_mnist.py` |
| SavedModel 导出 | `scripts/export_savedmodel.py` |
| TF.js 转换 | `scripts/` 下暂无独立入口，调用 `python -m math_formula_recognition.export.tfjs_converter` |
| 清理脚本 | `scripts/clean_annotations.py` |
| 主包配置 | `src/math_formula_recognition/config.py` |
| MNIST 数据 | `src/math_formula_recognition/data/datasets/mnist.py` |
| CNN 模型 | `src/math_formula_recognition/models/cnn_classifier.py` |
| 训练产物 | `outputs/checkpoints/mnist/` |
| TF.js 模型 | `web/frontend/public/models/mnist/` |
| 标注数据 | `data/annotations/` |

---

## 8. 常见问题

### 8.1 后端起不来：`ModuleNotFoundError: No module named 'app'`

需要 `cd web/backend` 再启动，或设置 `PYTHONPATH=web/backend`。

### 8.2 前端模型加载失败：`Provided weight data has no target variable: X`

权重名不对。重新跑 `PYTHONPATH=src python -m math_formula_recognition.export.tfjs_converter`。

### 8.3 训练很慢

MNIST + 这个 CNN 在 MacBook Air M1 上 ~2 分钟。如果更久，检查 CPU/GPU 占用。

### 8.4 前端识别准确率低

MNIST 训练数据是白字黑底、居中、20×20 笔画 + 4px padding。
确保：
- 画得**居中**、**粗细适中**（线宽 8px 合适）
- 不要画太小或太大（画满 280×280 的 60-80% 比较好）

### 8.5 装包时 protobuf 冲突

TensorFlow 和 tensorflowjs 有版本依赖。**已锁定**：

- tensorflow 2.19.0
- tensorflowjs 4.22.0
- protobuf 5.29.6

`environment.yml` 已写好正确版本。**不要**手动升级这三个中的任何一个。

### 8.6 conda 激活后命令还是找不到

每次新终端都要 `conda activate mathailatex`。环境**不会跨终端持续**。

### 8.7 想换 Python 版本 / TF 版本

1. 改 `environment.yml` 里的 `python=` 和 `tensorflow=` 版本
2. 删旧 env：`conda env remove -n mathailatex`
3. 重跑 `conda env create -f environment.yml`
4. **重新训练模型**（TF 版本不同 savedmodel 可能不兼容）

---

## 9. 完整流程速览（从零到识别）

```bash
# === 一次性 ===
conda env create -f environment.yml
conda activate mathailatex
pip install -e .
pip install -r web/backend/requirements.txt
cd web/frontend && npm install && cd ../..
cp web/backend/.env.example web/backend/.env

# === 每天 ===
# 终端 1：后端
cd web/backend && uvicorn app.main:app --reload --port 8000

# 终端 2：前端
cd web/frontend && npm run dev

# 浏览器：
# - http://localhost:5173/         首页
# - http://localhost:5173/annotate  标注页
# - http://localhost:5173/recognize 识别页

# === 重新训练（可选）===
cd /Users/pangyongsheng/Desktop/work/MathAI-LaTeX
PYTHONPATH=src python scripts/train_mnist.py
PYTHONPATH=src python -m math_formula_recognition.export.tfjs_converter
# 浏览器刷新即可看到新模型
```
