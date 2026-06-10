"""训练 MNIST 分类器。

用法（在项目根目录）：
    PYTHONPATH=src python scripts/train_mnist.py

产物：
    outputs/checkpoints/mnist/best.keras
    outputs/checkpoints/mnist/final.keras
    outputs/logs/mnist/
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

# 把 src/ 加到路径
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import tensorflow as tf

from math_formula_recognition.config import CHECKPOINTS_DIR, LOGS_DIR
from math_formula_recognition.data.datasets.mnist import load_mnist
from math_formula_recognition.models.cnn_classifier import build_cnn_classifier, compile_model


def main() -> None:
    # ---- 1. 加载数据 ----
    print("📦 加载 MNIST...")
    data = load_mnist(normalize=True, flatten=False)
    x_train, y_train = data["x_train"], data["y_train"]
    x_test, y_test = data["x_test"], data["y_test"]
    print(f"   训练集: {x_train.shape}, 测试集: {x_test.shape}")

    # ---- 2. 构建并编译模型 ----
    print("🧠 构建 CNN 模型...")
    model = build_cnn_classifier(input_shape=data["input_shape"], num_classes=10)
    model = compile_model(model, learning_rate=1e-3)
    model.summary()

    # ---- 3. 准备输出目录 ----
    ckpt_dir = CHECKPOINTS_DIR / "mnist"
    log_dir = LOGS_DIR / "mnist" / datetime.now().strftime("%Y%m%d-%H%M%S")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # ---- 4. Callbacks ----
    callbacks = [
        # 保存最优模型
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_dir / "best.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        # 早停
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    # ---- 5. 训练 ----
    print("\n🚀 开始训练...")
    history = model.fit(
        x_train,
        y_train,
        batch_size=128,
        epochs=10,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1,
    )

    # ---- 6. 在测试集上评估 ----
    print("\n📊 在测试集上评估...")
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"   test_loss: {test_loss:.4f}")
    print(f"   test_accuracy: {test_acc:.4f}")

    # ---- 7. 保存最终模型 ----
    final_path = ckpt_dir / "final.keras"
    model.save(str(final_path))
    print(f"\n✅ 最终模型已保存到: {final_path}")


if __name__ == "__main__":
    main()
