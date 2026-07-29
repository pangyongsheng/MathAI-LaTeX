"""MNIST 数据加载（PyTorch torchvision 版）。

关键约定：
- torchvision 的 MNIST 默认就是「白字黑底」，值域 [0,1]。
- 训练侧：ToTensor() + 可选 Normalize((0.1307,), (0.3081,))。
- 前端 preprocessMnist 也会把笔画反相成「白字黑底」。两边分布一致即可，
  训练侧不要再做 1-x，否则双重反相会变成「黑字白底」，分布翻转。
- 数据下载到 data/raw/MNIST/。
"""

from __future__ import annotations

from pathlib import Path

from torchvision import datasets, transforms

# 标准 MNIST 归一化参数
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def _build_transform(normalize: bool) -> transforms.Compose:
    ops: list[transforms.Transform] = [transforms.ToTensor()]
    if normalize:
        ops.append(transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)))
    return transforms.Compose(ops)


def get_mnist(data_root: Path, *, normalize: bool = True) -> dict:
    """加载 MNIST train / test 数据集。

    Returns:
        {
            "train_dataset": torchvision Dataset（(tensor, label_int)）,
            "test_dataset":  torchvision Dataset,
            "num_classes":    10,
            "input_shape":    (1, 28, 28),  # CHW
            "class_names":    ["0", ..., "9"],
        }
    """
    raw_root = data_root / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)
    tx = _build_transform(normalize)

    train_dataset = datasets.MNIST(
        root=str(raw_root), train=True, download=True, transform=tx
    )
    test_dataset = datasets.MNIST(
        root=str(raw_root), train=False, download=True, transform=tx
    )

    return {
        "train_dataset": train_dataset,
        "test_dataset": test_dataset,
        "num_classes": 10,
        "input_shape": (1, 28, 28),
        "class_names": [str(i) for i in range(10)],
    }


def get_class_names() -> list[str]:
    """类别名（数字 0-9）。"""
    return [str(i) for i in range(10)]