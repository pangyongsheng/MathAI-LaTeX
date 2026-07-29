"""ONNX Runtime 推理服务（后端侧）。

启动时加载 ONNX 模型 + labels.json，单例缓存。调用方通过 get_inference_service()
获取实例。

预处理跟前端 RecognizePage.tsx 的 preprocessMnist 算法等价：
  1. 找 bounding box（dark pixels）
  2. 裁剪 + 缩放到 20×20 + 居中到 28×28（黑底）
  3. ToTensor → [0,1] float32
  4. Normalize((0.1307,), (0.3081,))  ← MNIST 标准参数，跟训练一致
  5. NCHW [1, 1, 28, 28] 喂给 ONNX
"""

from __future__ import annotations

import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


# MNIST 归一化参数（跟训练一致）
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


class InferenceService:
    """ONNX 推理单例。"""

    def __init__(self, model_path: Path, labels_path: Path) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"找不到 ONNX 模型: {model_path}")
        if not labels_path.exists():
            raise FileNotFoundError(f"找不到 labels.json: {labels_path}")

        self.session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        labels_data = json.loads(labels_path.read_text(encoding="utf-8"))
        self.labels: list[str] = labels_data["labels"]

    def predict(self, image: Image.Image) -> tuple[str, float, list[float]]:
        """输入 PIL 灰度图，输出 (latex, confidence, probs[10])。"""
        # 1. preprocess: bbox / crop / scale / center / normalize
        x = self._preprocess(image)  # (1, 1, 28, 28) float32
        # 2. 推理
        outputs = self.session.run([self.output_name], {self.input_name: x})
        probs = outputs[0][0].astype(float)  # (10,)
        # 3. argmax
        idx = int(np.argmax(probs))
        return self.labels[idx], float(probs[idx]), probs.tolist()

    def _preprocess(self, image: Image.Image) -> np.ndarray:
        """灰度图 → 28×28 NCHW float32。"""
        # 确保是灰度图（前端 PNG 已经是灰度，但保险起见转一下）
        if image.mode != "L":
            image = image.convert("L")
        # 画板是 280×280，先 resize 到 28×28 当 mnist-style 输入
        img28 = image.resize((28, 28), Image.Resampling.LANCZOS)
        pixels = np.array(img28, dtype=np.uint8)  # (28, 28) 0-255

        # MNIST 风格预处理：bbox → crop → scale → center
        pixels = _mnist_preprocess(pixels, src_size=28)

        # ToTensor: [0,1] float32 + Normalize
        x = pixels.astype(np.float32) / 255.0
        x = (x - MNIST_MEAN) / MNIST_STD
        # NCHW
        return x.reshape(1, 1, 28, 28).astype(np.float32)


def _mnist_preprocess(pixels: np.ndarray, src_size: int = 28) -> np.ndarray:
    """bbox / crop / scale-to-20 / center-in-28 — 跟前端 RecognizePage 同算法。"""
    # 1. 找 bounding box（dark pixels < 128）
    mask = pixels < 128
    ys, xs = np.where(mask)
    if len(xs) == 0:
        # 空画板 → 全黑
        return np.zeros((src_size, src_size), dtype=np.uint8)

    min_x, max_x = xs.min(), xs.max()
    min_y, max_y = ys.min(), ys.max()

    # 2. 裁剪
    cropped = pixels[min_y : max_y + 1, min_x : max_x + 1]
    h, w = cropped.shape

    # 3. 缩放到 max(w,h) → 20，保持长宽比
    target_inner = 20
    scale = target_inner / max(w, h)
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    resized = np.array(
        Image.fromarray(cropped).resize((new_w, new_h), Image.Resampling.NEAREST),
        dtype=np.uint8,
    )

    # 4. 居中放在 28×28 黑底上
    final = np.zeros((src_size, src_size), dtype=np.uint8)
    off_x = (src_size - new_w) // 2
    off_y = (src_size - new_h) // 2
    final[off_y : off_y + new_h, off_x : off_x + new_w] = resized
    return final


# === 单例管理 ===

_default_service: InferenceService | None = None


def get_inference_service() -> InferenceService:
    """获取默认推理服务（懒加载单例）。"""
    global _default_service
    if _default_service is None:
        _default_service = _load_default_service()
    return _default_service


@lru_cache(maxsize=1)
def _load_default_service() -> InferenceService:
    """根据项目约定路径加载模型（项目根 = backend/ 的父目录）。"""
    from app.core.config import get_settings

    settings = get_settings()
    project_root = Path(__file__).resolve().parents[4]
    model_path = project_root / settings.model_dir / "mnist" / "model.onnx"
    labels_path = project_root / settings.model_dir / "mnist" / "labels.json"
    return InferenceService(model_path, labels_path)