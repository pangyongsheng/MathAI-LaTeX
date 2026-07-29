"""导出 MNIST 模型到 ONNX（CLI 入口）。

用法（在项目根目录）：
    PYTHONPATH=src python scripts/export_onnx.py

可选参数：
    --input  <path>   输入 .pt（默认 outputs/checkpoints/mnist/best.pt）
    --output <path>   输出 .onnx（默认 outputs/checkpoints/mnist/model.onnx）

每次都会重写 labels.json，保证和 ONNX 同步。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 把 src/ 加到路径
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from math_formula_recognition.config import CHECKPOINTS_DIR
from math_formula_recognition.data.datasets.mnist import get_class_names
from math_formula_recognition.export.onnx_exporter import export_onnx
from math_formula_recognition.labels import write_labels_json


def main() -> None:
    default_ckpt = CHECKPOINTS_DIR / "mnist" / "best.pt"
    default_onnx = CHECKPOINTS_DIR / "mnist" / "model.onnx"

    parser = argparse.ArgumentParser(description="导出 .pt checkpoint 到 ONNX")
    parser.add_argument(
        "--input",
        type=Path,
        default=default_ckpt,
        help=f"输入 .pt 路径（默认 {default_ckpt}）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_onnx,
        help=f"输出 .onnx 路径（默认 {default_onnx}）",
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"❌ 输入模型不存在: {args.input}")
        sys.exit(1)

    print(f"📦 输入: {args.input}")
    print(f"📂 输出: {args.output}")

    # 1. 导出 ONNX（含 softmax）
    export_onnx(args.input, args.output, num_classes=10)
    size_kb = args.output.stat().st_size / 1024
    print(f"✅ ONNX 已生成: {args.output} ({size_kb:.1f} KB)")

    # 2. 同步写 labels.json（与 ONNX 同目录）
    labels_path = args.output.parent / "labels.json"
    write_labels_json(get_class_names(), labels_path)
    print(f"✅ 标签表已生成: {labels_path}")


if __name__ == "__main__":
    main()