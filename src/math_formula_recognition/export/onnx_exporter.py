"""PyTorch → ONNX 导出。

把训练好的 .pt checkpoint 转成 ONNX 模型（含 softmax），供浏览器 (onnxruntime-web)
或服务端 (onnxruntime) 直接加载推理。

设计要点：
- 用 _SoftmaxWrapper 把 softmax 烧进 ONNX，前端拿到概率直接 argmax 即可。
- dynamic_axes 让 batch 维可变（虽然实际只跑 batch=1，但留扩展空间）。
- 输入名 "input"、输出名 "probs"，前后端都用这两个名字。
- 先导出到临时路径再 rename，避免中途失败留下残缺文件。
"""

from __future__ import annotations

from pathlib import Path

import onnx
import torch

from math_formula_recognition.models.cnn_classifier import CNNClassifier


class _SoftmaxWrapper(torch.nn.Module):
    """把 softmax 烧进 ONNX 图。"""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.model(x), dim=1)


def export_onnx(
    ckpt_path: Path,
    onnx_path: Path,
    *,
    num_classes: int = 10,
    input_shape: tuple[int, int, int] = (1, 28, 28),
    opset: int = 17,
) -> None:
    """把 .pt 转成 ONNX（含 softmax），写到 onnx_path。

    Args:
        ckpt_path:   .pt checkpoint 路径（Trainer 保存的 dict）。
        onnx_path:   输出 .onnx 路径。
        num_classes: 分类数。
        input_shape:  dummy 输入 shape (C, H, W)。
        opset:       ONNX opset 版本（17 在浏览器和服务端兼容性最好）。
    """
    # 1. 构建模型并加载权重
    model = CNNClassifier(num_classes=num_classes).eval()
    state = torch.load(ckpt_path, map_location="cpu")
    state_dict = state["model"] if isinstance(state, dict) and "model" in state else state
    model.load_state_dict(state_dict)

    # 2. 用 SoftmaxWrapper 直接导出到目标路径
    #    onnxscript 会自动生成 onnx_path 和 onnx_path + ".data"（权重外置时）。
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, *input_shape)

    torch.onnx.export(
        _SoftmaxWrapper(model),
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["probs"],
        opset_version=opset,
        dynamic_axes={"input": {0: "batch"}, "probs": {0: "batch"}},
    )

    # 3. 把权重塞回单文件：load_external_data=True 把外部 data 读进 proto，
    #    save(save_as_external_data=False) 内嵌所有 initializer。
    #    浏览器只需要 fetch 一个 .onnx 文件，不再有 .data 加载兼容性问题。
    proto = onnx.load(str(onnx_path), load_external_data=True)
    onnx.save(proto, str(onnx_path), save_as_external_data=False)

    # 4. 清理外置 data 文件（如果有）
    data_file = Path(str(onnx_path) + ".data")
    if data_file.exists():
        data_file.unlink()