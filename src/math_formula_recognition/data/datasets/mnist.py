"""MNIST 数据集加载器。

使用 TensorFlow 自带的 keras.datasets.mnist，无需手动下载。
首次调用时会自动从 https://storage.googleapis.com 拉取数据。
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf


def load_mnist(normalize: bool = True, flatten: bool = False) -> dict:
    """
    加载 MNIST 数据集。

    Args:
        normalize: 是否归一化到 [0, 1]
        flatten: 是否展平为向量（True 给全连接，False 给 CNN）

    Returns:
        dict with keys:
            - x_train, y_train: 训练集 (60000, 28, 28) / (60000,)
            - x_test, y_test:   测试集 (10000, 28, 28) / (10000,)
            - num_classes: 10
            - input_shape: (28, 28) 或 (784,)
    """
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # 转 float32
    x_train = x_train.astype(np.float32)
    x_test = x_test.astype(np.float32)

    if normalize:
        x_train /= 255.0
        x_test /= 255.0

    if flatten:
        x_train = x_train.reshape(-1, 784)
        x_test = x_test.reshape(-1, 784)
        input_shape: tuple[int, ...] = (784,)
    else:
        # CNN 期望 (N, H, W, C)
        x_train = x_train.reshape(-1, 28, 28, 1)
        x_test = x_test.reshape(-1, 28, 28, 1)
        input_shape = (28, 28, 1)

    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test,
        "num_classes": 10,
        "input_shape": input_shape,
    }


def get_class_names() -> list[str]:
    """类别名（数字 0-9）。"""
    return [str(i) for i in range(10)]
