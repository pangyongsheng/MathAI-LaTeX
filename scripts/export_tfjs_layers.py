"""PyTorch → Keras Sequential → TF.js layers_model 导出。

背景：onnx2tf 在我们的 MNIST CNN 上有 shape 推断 bug（产生 3136 这种错误值）。
绕过方案：直接在 Python 端用 Keras Sequential 重建等价 CNN，把 best.pt 的权重
按层映射到 Keras，存为 SavedModel，再用 tensorflowjs_converter 转 tfjs_layers_model。

权重映射：
  PyTorch Conv2d weight: (C_out, C_in, H, W)
       ↓ transpose (2, 3, 1, 0)
  Keras   Conv2D weight: (H, W, C_in, C_out)

  PyTorch Linear weight: (C_out, C_in)
       ↓ transpose
  Keras   Dense   weight: (C_in, C_out)

Keras 层命名（自动按 Sequential 顺序）:
  conv2d, conv2d_1, max_pooling2d, conv2d_2, conv2d_3, max_pooling2d_1,
  flatten, dense, dropout, dense_1
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import tensorflow as tf
import torch

from math_formula_recognition.models.cnn_classifier import CNNClassifier


def build_keras_cnn() -> tf.keras.Model:
    """重建跟 PyTorch CNN 等价的 Keras Sequential（最后一层不加 softmax）。"""
    return tf.keras.Sequential(
        [
            tf.keras.layers.Conv2D(
                32, kernel_size=3, padding="same", activation="relu", input_shape=(28, 28, 1)
            ),
            tf.keras.layers.Conv2D(32, kernel_size=3, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling2D(2),
            tf.keras.layers.Conv2D(64, kernel_size=3, padding="same", activation="relu"),
            tf.keras.layers.Conv2D(64, kernel_size=3, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling2D(2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(10),  # logits
        ],
        name="cnn_classifier",
    )


def map_pytorch_weights_to_keras(
    pt_model: CNNClassifier, keras_model: tf.keras.Model
) -> None:
    """按层序一一对应，把 PyTorch 权重搬到 Keras。

    PyTorch Sequential 子模块按 .features / .classifier 分组：
      features.0  -> conv2d        (Conv2d 32)
      features.2  -> conv2d_1      (Conv2d 32)
      features.5  -> conv2d_2      (Conv2d 64)
      features.7  -> conv2d_3      (Conv2d 64)
      classifier.1 -> dense         (Linear 128)
      classifier.4 -> dense_1       (Linear 10)

    Dropout / MaxPool / Flatten 没有权重。
    """
    """按层序一一对应，把 PyTorch 权重搬到 Keras。

    PyTorch Sequential 子模块按 .features / .classifier 分组：
      features.0  -> conv2d        (Conv2d 32)
      features.2  -> conv2d_1      (Conv2d 32)
      features.4  -> conv2d_2      (Conv2d 64)
      features.6  -> conv2d_3      (Conv2d 64)
      classifier.1 -> dense         (Linear 128)
      classifier.4 -> dense_1       (Linear 10)

    Dropout / MaxPool / Flatten 没有权重。
    """
    pt_state = pt_model.state_dict()

    # features Sequential 里有 ReLU 占位，所以 Conv2d 索引是 0, 2, 5, 7（不是 0, 2, 4, 6）
    pt_conv_names = ["features.0", "features.2", "features.5", "features.7"]
    keras_conv_names = ["conv2d", "conv2d_1", "conv2d_2", "conv2d_3"]
    pt_dense_names = ["classifier.1", "classifier.4"]
    keras_dense_names = ["dense", "dense_1"]

    new_weights = []  # 按 keras_model.layers 顺序

    for layer in keras_model.layers:
        lname = layer.name
        if lname in keras_conv_names:
            idx = keras_conv_names.index(lname)
            pt_prefix = pt_conv_names[idx]
            w_pt = pt_state[f"{pt_prefix}.weight"].numpy()  # (C_out, C_in, H, W)
            b_pt = pt_state[f"{pt_prefix}.bias"].numpy()    # (C_out,)
            w_keras = w_pt.transpose(2, 3, 1, 0)            # → (H, W, C_in, C_out)
            new_weights.append(w_keras)
            new_weights.append(b_pt)
        elif lname in keras_dense_names:
            idx = keras_dense_names.index(lname)
            pt_prefix = pt_dense_names[idx]
            w_pt = pt_state[f"{pt_prefix}.weight"].numpy()  # (C_out, C_in)
            b_pt = pt_state[f"{pt_prefix}.bias"].numpy()    # (C_out,)
            w_keras = w_pt.T                                 # → (C_in, C_out)
            new_weights.append(w_keras)
            new_weights.append(b_pt)
        # MaxPool / Flatten / Dropout 无权重，跳过

    keras_model.set_weights(new_weights)


def verify_keras_matches_pytorch(
    pt_model: CNNClassifier, keras_model: tf.keras.Model, n: int = 32
) -> None:
    """同一批 MNIST 输入，对比 PyTorch vs Keras 概率。"""
    from math_formula_recognition.config import DATA_DIR
    from math_formula_recognition.data.datasets.mnist import get_mnist

    data = get_mnist(DATA_DIR, normalize=False)  # 不要 Normalize：Keras 模型没收
    xs, ys = [], []
    for i, (x, y) in enumerate(data["test_dataset"]):
        if i >= n:
            break
        xs.append(x.numpy().transpose(1, 2, 0))  # CHW → HWC
        ys.append(int(y))

    xb_np = np.stack(xs).astype(np.float32)  # (n, 28, 28, 1)

    # PyTorch side
    pt_model.eval()
    with torch.no_grad():
        xb_torch = torch.from_numpy(xb_np.transpose(0, 3, 1, 2))  # NHWC → NCHW
        pt_probs = torch.softmax(pt_model(xb_torch), dim=1).numpy()

    # Keras side（logits + softmax）
    keras_logits = keras_model.predict(xb_np, verbose=0)
    keras_probs = tf.nn.softmax(keras_logits, axis=1).numpy()

    max_abs = float(np.max(np.abs(pt_probs - keras_probs)))
    pt_pred = pt_probs.argmax(1)
    keras_pred = keras_probs.argmax(1)
    agree = float((pt_pred == keras_pred).mean())

    print(f"  max|pt - keras|   = {max_abs:.3e}")
    print(f"  argmax 一致率    = {agree * 100:.1f}% ({n} 样本)")
    assert max_abs < 1e-4, f"PT/Keras 权重映射失败: max diff = {max_abs}"
    assert agree == 1.0, f"PT/Keras argmax 不一致: {agree}"
    print("  ✅ PT/Keras 权重映射完全一致")


def main() -> None:
    ckpt = ROOT / "outputs/checkpoints/mnist" / "best.pt"
    savedmodel_dir = ROOT / "outputs/exports/mnist/savedmodel_keras"
    if savedmodel_dir.exists():
        import shutil

        shutil.rmtree(savedmodel_dir)

    print("📦 加载 PyTorch 模型...")
    pt_model = CNNClassifier(num_classes=10).eval()
    state = torch.load(ckpt, map_location="cpu")
    state_dict = state["model"] if isinstance(state, dict) and "model" in state else state
    pt_model.load_state_dict(state_dict)

    # 诊断：打印 PyTorch 各层权重 norm
    print("\n🔍 PyTorch 各层权重 L2 norm:")
    for name, p in pt_model.named_parameters():
        print(f"  {name:25s} shape={tuple(p.shape)}  norm={p.norm().item():.4f}")

    print("\n🧠 重建 Keras Sequential...")
    keras_model = build_keras_cnn()
    keras_model.summary()

    print("🔄 映射 PyTorch 权重 → Keras...")
    map_pytorch_weights_to_keras(pt_model, keras_model)

    print("✅ 验证 PT/Keras 一致性...")
    verify_keras_matches_pytorch(pt_model, keras_model)

    print(f"💾 保存 SavedModel: {savedmodel_dir}")
    savedmodel_dir.mkdir(parents=True, exist_ok=True)
    # 用 export() 而不是 save()，避免 .h5 格式问题
    keras_model.export(str(savedmodel_dir))
    print("✅ SavedModel 导出完成")


if __name__ == "__main__":
    main()