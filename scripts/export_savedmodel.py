"""导出 .keras 模型为 SavedModel（TF.js 转换的中间产物）。

用法：
    PYTHONPATH=src python scripts/export_savedmodel.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 把 src/ 加到路径
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import tensorflow as tf


def main() -> None:
    parser = argparse.ArgumentParser(description="导出 .keras 为 SavedModel")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/checkpoints/mnist/best.keras"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/checkpoints/mnist/savedmodel"),
    )
    args = parser.parse_args()

    if args.output.exists():
        print(f"⏭️  SavedModel 已存在: {args.output}")
        return

    print(f"📦 加载 {args.input}")
    model = tf.keras.models.load_model(str(args.input))
    print(f"   输入: {model.input_shape}, 输出: {model.output_shape}")

    print(f"💾 导出到 {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.export(str(args.output))
    print("✅ 完成")


if __name__ == "__main__":
    main()
