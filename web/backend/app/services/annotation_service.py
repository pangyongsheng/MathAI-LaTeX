"""标注数据保存服务。"""

import base64
import json
import re
import uuid
from datetime import datetime
from pathlib import Path

from app.core.config import get_settings

settings = get_settings()

# 项目根目录（web/backend/app/services/annotation_service.py
# → 4 层向上 = 项目根）
PROJECT_ROOT = Path(__file__).resolve().parents[4]

# 标注数据目录
ANNOTATIONS_DIR = PROJECT_ROOT / "data" / "annotations"
IMAGES_DIR = ANNOTATIONS_DIR / "images"
LABELS_FILE = ANNOTATIONS_DIR / "labels.jsonl"


def _ensure_dirs() -> None:
    """确保目录存在。"""
    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    if not LABELS_FILE.exists():
        LABELS_FILE.touch()


def _decode_data_url(data_url: str) -> bytes:
    """把 dataURL 头去掉并 base64 解码。"""
    match = re.match(r"^data:image/\w+;base64,(.+)$", data_url, re.DOTALL)
    if not match:
        raise ValueError("image 字段必须是 dataURL 格式 (data:image/...;base64,...)")
    return base64.b64decode(match.group(1))


def save_annotation(formula_id: str, label: str, image_data_url: str) -> dict:
    """
    保存一条标注数据。

    每条记录用 UUID 唯一标识：
    - 图片: data/annotations/images/{uuid}.png（绝不覆盖）
    - 记录: {"id": uuid, "formula_id": "...", "label": "...", ...}
    """
    _ensure_dirs()

    # 1. 生成唯一 ID
    sample_id = str(uuid.uuid4())

    # 2. 保存图片（用唯一 ID，不会覆盖）
    image_bytes = _decode_data_url(image_data_url)
    image_path = IMAGES_DIR / f"{sample_id}.png"
    image_path.write_bytes(image_bytes)

    # 3. 追加 JSONL 记录
    record = {
        "id": sample_id,
        "formula_id": formula_id,  # 原始公式 ID（可重复）
        "label": label,            # LaTeX 公式
        "image_path": str(image_path.relative_to(PROJECT_ROOT)),
        "saved_at": datetime.utcnow().isoformat() + "Z",
    }
    with LABELS_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {
        "ok": True,
        "id": sample_id,
        "formula_id": formula_id,
        "path": str(image_path.relative_to(PROJECT_ROOT)),
        "saved_at": record["saved_at"],
    }
