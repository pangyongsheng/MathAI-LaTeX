"""标签表单一真理源（前后端共用）。

格式：
    {
        "schema_version": 1,
        "labels": ["0", "1", ..., "9"]
    }

模型输出向量的索引 i 对应 labels[i]。导出 ONNX 时由训练脚本写入，
推理时由后端 / 前端加载，不允许在任何地方硬编码类别列表。
"""

from __future__ import annotations

import json
from pathlib import Path

SCHEMA_VERSION = 1


def write_labels_json(labels: list[str], path: Path) -> None:
    """把标签表写到 path（与 ONNX 模型同目录）。"""
    payload = {
        "schema_version": SCHEMA_VERSION,
        "labels": list(labels),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_labels_json(path: Path) -> list[str]:
    """读取 labels.json，校验 schema_version。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported labels.json schema_version={payload.get('schema_version')!r} "
            f"(expected {SCHEMA_VERSION})"
        )
    labels = payload.get("labels")
    if not isinstance(labels, list) or not all(isinstance(s, str) for s in labels):
        raise ValueError("labels.json 'labels' must be a list of strings")
    return labels