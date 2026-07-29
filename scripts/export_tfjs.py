"""ONNX → TensorFlow.js 模型导出。

链路：
  model.onnx  →  onnx-tf  →  SavedModel/  →  tensorflowjs  →  tfjs 模型

用法：
    PYTHONPATH=src python scripts/export_tfjs.py

产物（默认写到 outputs/exports/mnist/tfjs/）：
    model.json
    weights.bin
    labels.json
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    print("▶", " ".join(cmd))
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode:
        sys.exit(result.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="ONNX → TF.js 模型导出")
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "outputs/checkpoints/mnist/model.onnx",
        help="输入 ONNX 模型路径",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/exports/mnist/tfjs",
        help="输出 TF.js 模型目录",
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"❌ 找不到 ONNX: {args.input}，先跑 export_onnx.py")
        sys.exit(1)

    args.output.mkdir(parents=True, exist_ok=True)
    savedmodel_dir = args.output.parent / "savedmodel"
    if savedmodel_dir.exists():
        shutil.rmtree(savedmodel_dir)

    # 1. ONNX → SavedModel（用 onnx-tf）
    print("📦 ONNX → SavedModel...")
    import onnx
    import tensorflow as tf
    from onnx_tf.backend import prepare

    onnx_model = onnx.load(str(args.input))
    tf_rep = prepare(onnx_model)
    tf_rep.export_graph(str(savedmodel_dir))
    print(f"   SavedModel: {savedmodel_dir}")

    # 2. SavedModel → TF.js
    print("📦 SavedModel → TF.js...")
    run(
        [
            "tensorflowjs_converter",
            "--input_format=tf_saved_model",
            "--output_format=tfjs_layers_model",
            str(savedmodel_dir),
            str(args.output),
        ]
    )

    # 3. 同步 labels.json 到 TF.js 模型目录
    labels_src = args.input.parent / "labels.json"
    if labels_src.exists():
        shutil.copy2(labels_src, args.output / "labels.json")
        print(f"✅ labels.json 复制到 {args.output}")

    # 4. 清理中间产物
    shutil.rmtree(savedmodel_dir)

    # 5. 列出产物
    print(f"\n✅ TF.js 模型已生成: {args.output}")
    for f in sorted(args.output.iterdir()):
        size_kb = f.stat().st_size / 1024
        print(f"   {f.name:20s} {size_kb:>8.1f} KB")


if __name__ == "__main__":
    main()