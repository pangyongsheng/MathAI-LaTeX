"""训练 MNIST 分类器（PyTorch）。

用法（在项目根目录）：
    PYTHONPATH=src python scripts/train_mnist.py

产物：
    outputs/checkpoints/mnist/best.pt
    outputs/checkpoints/mnist/final.pt
    outputs/checkpoints/mnist/labels.json
"""

from __future__ import annotations

import sys
from pathlib import Path

# 把 src/ 加到路径
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from math_formula_recognition.config import CHECKPOINTS_DIR, DATA_DIR
from math_formula_recognition.data.datasets.mnist import get_mnist
from math_formula_recognition.labels import write_labels_json
from math_formula_recognition.models.cnn_classifier import CNNClassifier
from math_formula_recognition.training.trainer import Trainer, TrainerConfig, evaluate


def main() -> None:
    # ---- 1. 加载数据 ----
    print("📦 加载 MNIST...")
    data = get_mnist(DATA_DIR, normalize=True)
    train_ds = data["train_dataset"]
    test_ds = data["test_dataset"]
    print(f"   训练集: {len(train_ds)}  测试集: {len(test_ds)}")

    # ---- 2. 构建模型 ----
    print("🧠 构建 CNN 模型...")
    model = CNNClassifier(num_classes=data["num_classes"], dropout=0.3)
    print(model)

    # ---- 3. 训练 ----
    print("\n🚀 开始训练...")
    cfg = TrainerConfig(
        epochs=10,
        batch_size=128,
        lr=1e-3,
        val_split=0.1,
        patience=3,
        ckpt_dir=CHECKPOINTS_DIR / "mnist",
        device="cpu",
    )
    trainer = Trainer(model, train_ds, cfg)
    best_path = trainer.fit()

    # ---- 4. 在测试集上评估（用 best 权重）----
    print("\n📊 在测试集上评估...")
    state = torch.load(best_path, map_location="cpu")
    model.load_state_dict(state["model"])
    test_loss, test_acc = evaluate(model, test_ds, batch_size=256, device="cpu")
    print(f"   test_loss: {test_loss:.4f}")
    print(f"   test_accuracy: {test_acc:.4f}")

    # ---- 5. 写 labels.json（与 ONNX 同目录，避免漂移）----
    labels_path = CHECKPOINTS_DIR / "mnist" / "labels.json"
    write_labels_json(data["class_names"], labels_path)
    print(f"\n✅ 最佳模型: {best_path}")
    print(f"✅ 标签表:   {labels_path}")


if __name__ == "__main__":
    main()