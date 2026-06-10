"""把 SavedModel 导出为 TF.js 格式（纯 TF Python，无额外包）。

TF.js 格式：
- model.json: 包含 modelTopology + weightsManifest
- *.bin: 权重二进制

用法（在项目根目录）：
    PYTHONPATH=src python -m math_formula_recognition.export.tfjs_converter

内部调用：
    1. tf.keras.models.load_model(...)  加载 .keras
    2. model.export(...)  存 SavedModel（如果还没存）
    3. tf.saved_model.load(...)  读 SavedModel
    4. 遍历所有变量，拼接成单个 .bin
    5. 写 model.json（layers-model 格式）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


def export_savedmodel(keras_path: Path, savedmodel_dir: Path) -> None:
    """从 .keras 导出 SavedModel（如果还没导过）。"""
    if savedmodel_dir.exists():
        print(f"   SavedModel 已存在: {savedmodel_dir}")
        return
    print(f"   从 {keras_path} 导出 SavedModel...")
    model = tf.keras.models.load_model(str(keras_path))
    model.export(str(savedmodel_dir))
    print(f"   SavedModel 已导出")


def collect_weights(keras_path: Path) -> tuple[list[np.ndarray], list[dict]]:
    """直接从 .keras 模型取权重，手动拼 layer-prefixed 名字（TF.js 4 期望的格式）。"""
    model = tf.keras.models.load_model(str(keras_path))
    weights = []
    specs = []
    for layer in model.layers:
        # 跳过没有权重的层（InputLayer、MaxPool、Flatten、Dropout）
        if not layer.weights:
            continue
        for w in layer.weights:
            arr = w.numpy()
            # Keras 3 里 w.name 只有变量名（"kernel"/"bias"），
            # 手动拼成 TF.js 期望的 "{layer.name}/{variable_name}"
            var_name = w.name.split(":")[0]  # 去掉 ":0" 后缀
            full_name = f"{layer.name}/{var_name}"
            weights.append(arr)
            specs.append({
                "name": full_name,
                "shape": list(arr.shape),
                "dtype": "float32",
            })
    return weights, specs


def build_model_json(keras_path: Path, weights: list[np.ndarray], specs: list[dict]) -> dict:
    """构建 model.json（layers-model 格式，Keras 2 兼容）。"""
    model = tf.keras.models.load_model(str(keras_path))
    topology_str = model.to_json()
    topology = json.loads(topology_str)

    # Keras 3 → Keras 2 兼容转换（TF.js 历史期望 Keras 2 格式）
    def _convert_keras3_to_keras2(obj):
        if isinstance(obj, dict):
            # InputLayer: batch_shape → batch_input_shape
            if "batch_shape" in obj:
                obj["batch_input_shape"] = obj.pop("batch_shape")
            return {k: _convert_keras3_to_keras2(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_convert_keras3_to_keras2(v) for v in obj]
        return obj

    topology = _convert_keras3_to_keras2(topology)

    # TF.js 需要每个 weight 带 offset/size
    offset = 0
    for w, spec in zip(weights, specs):
        size = int(np.prod(w.shape))
        spec["offset"] = offset
        spec["size"] = size
        offset += size
    return {
        "modelTopology": topology,
        "format": "layers-model",
        "generatedBy": "math-formula-recognition",
        "convertedBy": "tfjs_converter.py (pure TF)",
        "weightsManifest": [
            {
                "paths": ["weights.bin"],
                "weights": specs,
            }
        ],
    }


def export_to_tfjs(keras_path: Path, output_path: Path) -> None:
    """主入口：从 .keras 一路导出到 TF.js 格式。"""
    output_path.mkdir(parents=True, exist_ok=True)

    # 1. 收集权重（直接从 .keras，名字与 TF.js 兼容）
    print("🔍 收集权重...")
    weights, specs = collect_weights(keras_path)
    total_params = sum(int(np.prod(w.shape)) for w in weights)
    print(f"   共 {len(weights)} 个权重张量，{total_params:,} 个参数")
    print("   权重名:")
    for s in specs:
        print(f"     {s['name']:30s} {s['shape']}")

    # 2. 写权重二进制
    print("💾 写权重文件...")
    weights_bin = output_path / "weights.bin"
    all_bytes = b"".join(w.astype(np.float32).tobytes() for w in weights)
    weights_bin.write_bytes(all_bytes)
    print(f"   {weights_bin.name}: {len(all_bytes):,} bytes")

    # 3. 写 model.json
    print("💾 写 model.json...")
    model_json = build_model_json(keras_path, weights, specs)
    model_json_path = output_path / "model.json"
    model_json_path.write_text(json.dumps(model_json, indent=2), encoding="utf-8")
    print(f"   {model_json_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="导出 Keras 模型到 TF.js 格式（纯 Python）")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/checkpoints/mnist/best.keras"),
        help="输入 .keras 模型路径",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("web/frontend/public/models/mnist"),
        help="输出 TF.js 目录",
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"❌ 输入模型不存在: {args.input}")
        sys.exit(1)

    print(f"📦 输入: {args.input}")
    print(f"📂 输出: {args.output}")
    export_to_tfjs(args.input, args.output)

    # 列出文件
    print("\n✅ 导出完成！生成文件:")
    total_size = 0
    for f in sorted(args.output.iterdir()):
        size = f.stat().st_size
        total_size += size
        print(f"   {f.name:30s} {size:>10,} bytes")
    print(f"   {'─' * 42}")
    print(f"   {'总计':30s} {total_size:>10,} bytes ({total_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
