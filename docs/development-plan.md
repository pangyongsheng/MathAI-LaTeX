# 📋 TensorFlow.js 手写数学公式识别项目 — 完整开发计划

> **先给你打个预防针**：手写数学公式识别（Handwritten Math Recognition）是**学术界尚未完全攻克**的难题（参考 CROHME 国际竞赛），但作为 TF.js 练手项目完全可行。我的建议是：**分阶段实现**——先做"单字符识别"打基础，再做"公式识别"。一口吃不成胖子。

---

## 一、项目整体架构

```
┌─────────────┐     ┌──────────────┐     ┌──────────────┐     ┌────────────┐
│ Canvas 画板  │ ──> │ 图像预处理   │ ──> │ TF.js 模型   │ ──> │ LaTeX 渲染 │
│ (HTML5)      │     │ (resize/归一化)│     │ (CNN/Seq2Seq)│     │ (KaTeX)    │
└─────────────┘     └──────────────┘     └──────────────┘     └────────────┘
   鼠标/手写输入     28×28 / 100×100      浏览器端推理            显示公式
```

---

## 二、技术栈推荐

| 类别 | 推荐选择 | 理由 |
|------|---------|------|
| **构建工具** | Vite | TF.js 官方推荐，零配置热更新 |
| **前端框架** | React 18 + TypeScript | 生态成熟，适合练手复杂项目 |
| **TF.js** | `@tensorflow/tfjs` (CPU/GPU) | 核心 |
| **画板库** | 自实现 + `perfect-freehand` | 体验更像真实书写 |
| **LaTeX 渲染** | **KaTeX** | 比 MathJax 轻量 10×，速度快 |
| **状态管理** | Zustand（轻量） | 比 Redux 适合练手项目 |
| **UI 库** | Tailwind CSS + shadcn/ui | 现代化、好用 |
| **测试** | Vitest + Playwright | TF.js 模型测试用 |

**不推荐**：纯原生 JS（状态管理会乱）、Angular（对新手重）。

---

## 三、分阶段开发路线（8-12 周）

### 🟢 Phase 0：环境搭建（1-2 天）

**目标**：跑通最小 TF.js Hello World

```bash
# 1. 初始化项目
npm create vite@latest math-formula-recognition -- --template react-ts
cd math-formula-recognition
npm install @tensorflow/tfjs @tensorflow/tfjs-backend-webgpu
npm install katex react-katex perfect-freehand zustand
npm install -D tailwindcss @types/katex
```

**学习内容**：
- Tensor 的概念：`tf.tensor()`, `tf.tensor2d()`, `tf.tensor4d()`
- 模型生命周期：`tf.loadLayersModel()` / `model.save()`
- 浏览器后端：WebGL / WebGPU / CPU 的区别
- 内存管理：`tf.dispose()`, `tf.tidy()`

**验证点**：能在浏览器里跑通 TF.js 官方 MNIST 示例（识别单个数字 0-9）。

---

### 🟢 Phase 1：单字符识别 MVP（1-2 周）

**目标**：画一个数字 / 字母 → 模型识别 → 显示结果

#### 1.1 画板组件开发

```typescript
// src/components/Canvas.tsx
import { useRef, useState } from 'react'
import { getStroke } from 'perfect-freehand'

export function DrawingCanvas({ onStroke, width = 280, height = 280 }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [points, setPoints] = useState<number[][]>([])

  const handlePointerDown = (e: React.PointerEvent) => {
    setPoints([[e.clientX, e.clientY, e.pressure]])
  }

  const handlePointerMove = (e: React.PointerEvent) => {
    if (e.buttons !== 1) return
    setPoints(prev => [...prev, [e.clientX, e.clientY, e.pressure]])
  }

  const handlePointerUp = () => {
    const stroke = getStroke(points, { size: 8, thinning: 0.5 })
    onStroke(stroke)
    setPoints([])
  }

  return <canvas ref={canvasRef} width={width} height={height}
    onPointerDown={handlePointerDown}
    onPointerMove={handlePointerMove}
    onPointerUp={handlePointerUp} />
}
```

#### 1.2 图像预处理

```typescript
// src/utils/preprocess.ts
import * as tf from '@tensorflow/tfjs'

export function preprocessCanvas(canvas: HTMLCanvasElement): tf.Tensor {
  return tf.tidy(() => {
    // 1. 转为 tensor
    let tensor = tf.browser.fromPixels(canvas, 1) // 灰度图

    // 2. resize 到 28×28（MNIST 标准）
    tensor = tf.image.resizeBilinear(tensor, [28, 28])

    // 3. 归一化到 [0, 1]
    tensor = tensor.div(255.0)

    // 4. 反转颜色（黑底白字，匹配 MNIST）
    tensor = tf.sub(1, tensor)

    // 5. 增维 [1, 28, 28, 1]
    return tensor.expandDims(0)
  })
}
```

#### 1.3 模型训练

**方案 A：直接加载预训练模型**（推荐新手先跑通）
```typescript
import * as tf from '@tensorflow/tfjs'
const model = await tf.loadLayersModel('/models/mnist/model.json')
```

**方案 B：自己训练**（更有学习价值）
```python
# train_mnist.py (用 Python 训练再转 TF.js)
import tensorflow as tf
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, 3, activation='relu', input_shape=(28,28,1)),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))
model.save('mnist_tfjs', save_format='tfjs')
```

**验证点**：能在画板上画数字 "7"，模型输出 `[0.01, 0.02, ..., 0.95, ...]`，argmax = 7。

---

### 🟡 Phase 2：数学符号识别（2-3 周）

**目标**：识别 0-9 + 基础运算符（+、-、×、÷、(、)、=、x、y、a、b 等）

#### 2.1 数据集

| 数据集 | 内容 | 链接 |
|--------|------|------|
| **CROHME** | 手写数学符号（101 类） | https://www.kaggle.com/datasets/aidapearson/ocr-data |
| **HASyv2** | 手写符号 | https://www.kaggle.com/datasets/landlord/hasyv2 |
| **EMNIST** | 字母 + 数字（合并 MNIST） | https://www.kaggle.com/datasets/crawford/emnist |

#### 2.2 训练多分类模型

```typescript
// src/training/train-symbols.ts
const NUM_CLASSES = 50  // 数字+字母+运算符

const model = tf.sequential({
  layers: [
    tf.layers.conv2d({ inputShape: [64, 64, 1], kernelSize: 3, filters: 32, activation: 'relu' }),
    tf.layers.maxPooling2d({ poolSize: 2 }),
    tf.layers.conv2d({ kernelSize: 3, filters: 64, activation: 'relu' }),
    tf.layers.maxPooling2d({ poolSize: 2 }),
    tf.layers.conv2d({ kernelSize: 3, filters: 128, activation: 'relu' }),
    tf.layers.flatten(),
    tf.layers.dropout({ rate: 0.5 }),
    tf.layers.dense({ units: 256, activation: 'relu' }),
    tf.layers.dense({ units: NUM_CLASSES, activation: 'softmax' })
  ]
})
```

**关键技巧**：
- ✅ 数据增强：随机旋转 ±10°、平移、缩放
- ✅ 输入尺寸改 64×64（数学符号比数字更复杂）
- ✅ 二值化处理：固定阈值 0.5 转黑白
- ❌ 不要一上来就上 Transformer（先搞定 CNN 基础）

**验证点**：能识别 30+ 类别，top-1 准确率 > 85%。

---

### 🟠 Phase 3：符号分割 + 结构分析（3-4 周）⭐ 核心难点

**目标**：识别整个公式 `x^2 + \frac{1}{2}` 而不是孤立字符

#### 3.1 整体方案

**方案 A：基于分割的传统方法**（推荐练手）
```
输入图像 → 投影分割(垂直/水平) → 识别每个字符 → 语法分析 → LaTeX
```

**方案 B：端到端 Seq2Seq**（进阶，参考 im2markup）
```
输入图像 → CNN Encoder → RNN/Transformer Decoder → LaTeX 字符串
```

#### 3.2 方案 A 实现思路

**Step 1：连通域分析找符号**
```typescript
// 用 OpenCV.js 或自实现 flood-fill
import cv from '@techstark/opencv-js'

export function segmentSymbols(canvas: HTMLCanvasElement): BoundingBox[] {
  const src = cv.imread(canvas)
  cv.cvtColor(src, src, cv.COLOR_RGBA2GRAY)
  cv.threshold(src, src, 128, 255, cv.THRESH_BINARY_INV)

  // 找连通域
  const contours = new cv.MatVector()
  const hierarchy = new cv.Mat()
  cv.findContours(src, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

  const boxes: BoundingBox[] = []
  for (let i = 0; i < contours.size(); i++) {
    const rect = cv.boundingRect(contours.get(i))
    if (rect.width > 5 && rect.height > 5) boxes.push(rect)
  }
  return boxes
}
```

**Step 2：空间关系分析**
```typescript
// 判断符号的相对位置关系
type Relation = 'superscript' | 'subscript' | 'fraction-numerator' | 'fraction-denominator' | 'inline'

function analyzeLayout(boxes: BoundingBox[]): Token[] {
  // 启发式规则：
  // 1. 如果两个框垂直堆叠且下框有水平分数线 → 分式
  // 2. 如果小框在右上角 → 上标
  // 3. 如果小框在右下角 → 下标
  // ...
}
```

**Step 3：组装 LaTeX 字符串**
```typescript
function buildLatex(tokens: Token[]): string {
  return tokens.map(t => {
    switch (t.relation) {
      case 'superscript': return `${t.base}^{${t.sup}}`
      case 'subscript':   return `${t.base}_{${t.sub}}`
      case 'fraction':    return `\\frac{${t.num}}{${t.den}}`
      default:            return t.symbol
    }
  }).join(' ')
}
```

**验证点**：能识别 `2x + 1`、`x^2`、`\frac{a}{b}` 这类简单公式。

---

### 🔴 Phase 4：端到端模型（可选，4-6 周）

**如果你想做到 SOTA 水平**，参考这两个项目：

- **im2markup**（深度学习经典方案）：https://github.com/harvardnlp/im2markup
- **pix2tex / LaTeX-OCR**：https://github.com/lukas-blecher/LaTeX-OCR

**架构**：
```
[图片] → CNN Encoder → Bi-LSTM/Transformer → Attention → LSTM Decoder → [LaTeX tokens]
```

**数据集**：
- **im2latex-100k**：10 万张渲染公式图 + LaTeX 源码

**TF.js 部署**（关键步骤）：
```bash
# Python 训练后转换
tensorflowjs_converter --input_format=keras model.h5 tfjs_model/
```

```typescript
// TF.js 推理
import * as tf from '@tensorflow/tfjs'
const model = await tf.loadGraphModel('/models/im2latex/model.json')

export async function predictLatex(canvas: HTMLCanvasElement): Promise<string> {
  const input = preprocessCanvas(canvas) // [1, 100, 100, 1] 或 [1, 256, 64, 1]
  const output = await model.predict(input) as tf.Tensor
  // greedy decode 或 beam search
  return decodeTokens(output)
}
```

---

### 🟣 Phase 5：UI 完善 + 部署（1 周）

#### 5.1 完整 UI

```typescript
// src/App.tsx
export function App() {
  const [latex, setLatex] = useState('')

  return (
    <div className="grid grid-cols-2 gap-4 p-4">
      <DrawingCanvas onChange={async (canvas) => {
        const result = await recognize(canvas)
        setLatex(result)
      }}/>

      <div className="border p-4">
        <BlockMath math={latex || '\\text{请书写公式}'} />
        <code className="mt-4 block text-sm">{latex}</code>
      </div>
    </div>
  )
}
```

#### 5.2 部署选项

| 平台 | 适合度 | 备注 |
|------|--------|------|
| **Vercel / Netlify** | ⭐⭐⭐⭐⭐ | 静态前端，零成本 |
| **GitHub Pages** | ⭐⭐⭐⭐ | 免费但要配 Actions |
| **Hugging Face Spaces** | ⭐⭐⭐ | 如果要 demo 展示 |
| **Cloudflare Pages** | ⭐⭐⭐⭐ | 国内访问友好 |

---

## 四、关键学习资源

### 📚 TF.js 入门
- 官方教程：https://www.tensorflow.org/js/tutorials
- 《Learning TensorFlow.js》- O'Reilly 书
- 实战练手：https://github.com/tensorflow/tfjs-examples（官方示例仓库）

### 📚 手写公式识别论文
- CROHME 比赛官网：http://www.iapr-tc11.org/mediawiki/index.php/CROHME
- im2markup 论文：https://arxiv.org/abs/1609.04938
- 最新 SOTA：https://arxiv.org/abs/2104.14350

### 📚 数据集
- CROHME：https://www.kaggle.com/datasets/aidapearson/ocr-data
- im2latex-100k：https://zenodo.org/record/56198#.Yq0HM5pBy3B
- HASyv2：https://www.kaggle.com/datasets/landlord/hasyv2

---

## 五、风险与避坑

| 坑 | 解决方案 |
|----|---------|
| ❌ 想一口吃成胖子做端到端 | ✅ 先做字符级 + 结构分析 |
| ❌ 直接训练 100 类符号 | ✅ 先做 10 类数字 → 30 类 → 100 类 |
| ❌ 不做数据增强 | ✅ 必做：旋转、平移、缩放 |
| ❌ 模型在浏览器里很慢 | ✅ 用 WebGL/WebGPU 后端，量化模型 |
| ❌ 浏览器内存爆炸 | ✅ 用 `tf.tidy()` 和 `tf.dispose()` |
| ❌ 想要 100% 准确率 | ✅ 现实目标：top-1 > 85%，top-5 > 95% |

---

## 六、里程碑 Checklist

- [ ] **Week 1-2**：TF.js Hello World + 加载 MNIST 模型识别数字
- [ ] **Week 3-4**：单字符数学符号识别（30 类，准确率 > 85%）
- [ ] **Week 5-8**：连通域分割 + 空间关系分析 + 输出 LaTeX
- [ ] **Week 9-10**：端到端模型（可选）
- [ ] **Week 11-12**：UI 完善 + 部署上线

---

## 七、立即开始

```bash
# 第一步
npm create vite@latest math-formula-recognition -- --template react-ts
cd math-formula-recognition
npm install @tensorflow/tfjs katex react-katex perfect-freehand

# 第二步：把官方 MNIST 示例跑通
npx degit tensorflow/tfjs-examples/mnist src/

# 第三步：在画板上画画，看看模型能不能识别
# 第四步：开始 Phase 1 自定义训练
```

**我的建议**：先从 Phase 1（单字符识别）开始，做到能稳定识别 10 个数字，再决定要不要继续深入结构分析。这样 2-3 周就能看到成果，给你正反馈。

---

## 八、下一步可选方向

1. 🚀 **直接开始 Phase 0 的环境搭建和代码实现**
2. 📊 **深入讲解某个具体算法（如连通域分割、Seq2Seq 架构）**
3. 🎨 **先做 UI 原型，确定交互方式**
