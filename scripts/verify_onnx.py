"""校验导出的 ONNX：对比 PyTorch 和 ONNX Runtime 在同一批 MNIST 上的输出。

用法：
    PYTHONPATH=src python scripts/verify_onnx.py

通过条件（全部满足）：
    1. max|pt_probs - onnx_probs| < 1e-4
    2. argmax 100% 一致
    3. ONNX 每行 softmax 求和 ≈ 1
"""

from __future__ import annotations

import sys
from pathlib import Path

# 把 src/ 加到路径
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import onnxruntime as ort
import torch

from math_formula_recognition.config import CHECKPOINTS_DIR, DATA_DIR
from math_formula_recognition.data.datasets.mnist import get_mnist
from math_formula_recognition.models.cnn_classifier import CNNClassifier


def main(n: int = 32, atol: float = 1e-4) -> None:
    ckpt_path = CHECKPOINTS_DIR / "mnist" / "best.pt"
    onnx_path = CHECKPOINTS_DIR / "mnist" / "model.onnx"

    if not ckpt_path.exists():
        print(f"❌ 找不到 {ckpt_path}，先跑 train_mnist.py")
        sys.exit(1)
    if not onnx_path.exists():
        print(f"❌ 找不到 {onnx_path}，先跑 export_onnx.py")
        sys.exit(1)

    # 1. 加载 PyTorch 模型
    print("📦 加载 PyTorch 模型...")
    pt_model = CNNClassifier().eval()
    state = torch.load(ckpt_path, map_location="cpu")
    state_dict = state["model"] if isinstance(state, dict) and "model" in state else state
    pt_model.load_state_dict(state_dict)

    # 2. 加载 ONNX 模型
    print(f"📦 加载 ONNX 模型: {onnx_path}")
    sess = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    # 校验输入/输出名字
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    assert in_name == "input", f"输入名={in_name!r}，期望 'input'"
    assert out_name == "probs", f"输出名={out_name!r}，期望 'probs'"

    # 3. 取 N 个 MNIST 测试样本
    print(f"📊 取 {n} 个测试样本...")
    data = get_mnist(DATA_DIR, normalize=True)
    xs, ys = [], []
    for i, (x, y) in enumerate(data["test_dataset"]):
        if i >= n:
            break
        xs.append(x)
        ys.append(y)
    xb = torch.stack(xs)  # (n, 1, 28, 28)
    yb = torch.tensor(ys)

    # 4. PyTorch 推理（logits → softmax 跟 ONNX 对齐）
    print("🚀 PyTorch 推理...")
    with torch.no_grad():
        pt_probs = torch.softmax(pt_model(xb), dim=1).numpy()

    # 5. ONNX 推理
    print("🚀 ONNX 推理...")
    onnx_out = sess.run([out_name], {in_name: xb.numpy()})[0]

    # 6. 对比
    max_abs = float(np.max(np.abs(pt_probs - onnx_out)))
    pt_pred = pt_probs.argmax(axis=1)
    onnx_pred = onnx_out.argmax(axis=1)
    argmax_agree = float((pt_pred == onnx_pred).mean())
    row_sums = onnx_out.sum(axis=1)

    print()
    print(f"  max|pt - onnx|  = {max_abs:.3e}   (atol={atol})")
    print(f"  argmax 一致率   = {argmax_agree * 100:.1f}%   ({n} 样本)")
    print(f"  ONNX softmax 和 = {row_sums.min():.6f} ~ {row_sums.max():.6f}")
    print()

    ok = (
        max_abs < atol
        and argmax_agree == 1.0
        and np.allclose(row_sums, 1.0, atol=1e-3)
    )
    if ok:
        print("✅ PASS：PyTorch 与 ONNX 输出完全一致")
    else:
        print("❌ FAIL：PyTorch 与 ONNX 输出不一致")
        sys.exit(1)


if __name__ == "__main__":
    main()