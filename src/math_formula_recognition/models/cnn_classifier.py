"""用于 MNIST 的简单 CNN 分类器（PyTorch 版）。

结构等价于原 Keras Sequential：
  Conv(32) → Conv(32) → MaxPool →
  Conv(64) → Conv(64) → MaxPool →
  Flatten → Dense(128) → Dropout → Dense(num_classes)

输入约定：CHW  (N, 1, 28, 28) float32，值域 [0,1]（训练时还会做 Normalize）。
forward() 返回 logits（不带 softmax），CrossEntropyLoss 接收 logits。
forward_with_softmax() 用于 ONNX 导出，前端拿到的就是概率。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNClassifier(nn.Module):
    def __init__(self, num_classes: int = 10, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

    def forward_with_softmax(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward(x), dim=1)


if __name__ == "__main__":
    # quick sanity check
    m = CNNClassifier()
    m.eval()
    with torch.no_grad():
        out = m(torch.zeros(1, 1, 28, 28))
    print("logits shape:", tuple(out.shape))
    print(m)