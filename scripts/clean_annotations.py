"""清理 data/annotations/ 里的重复数据和孤儿图片。

背景：之前用 formula_id 当文件名导致多次标注互相覆盖。
现在用 UUID 但旧数据还在。跑这个脚本一次性清掉。

去重规则：
- JSONL 里同 `id` 的记录，保留最后一条
- 引用了不存在图片的记录 → 删
- IMAGES_DIR 里有但 JSONL 没引用的图片 → 删

用法（在项目根目录）：
    PYTHONPATH=src python scripts/clean_annotations.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# 把 src/ 加到路径（项目根）
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from math_formula_recognition.config import ANNOTATIONS_DIR  # noqa: E402

IMAGES_DIR = ANNOTATIONS_DIR / "images"
LABELS_FILE = ANNOTATIONS_DIR / "labels.jsonl"


def main() -> None:
    if not LABELS_FILE.exists():
        print("❌ labels.jsonl 不存在，无需清理")
        return

    # 1. 读 JSONL
    with LABELS_FILE.open("r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    print(f"读取到 {len(lines)} 条记录")

    # 2. 按 id 去重（保留最后一条）
    seen: dict[str, dict] = {}
    for line in lines:
        try:
            rec = json.loads(line)
            rec_id = rec.get("id")
            if rec_id:
                seen[rec_id] = rec
        except json.JSONDecodeError:
            print(f"⚠️  跳过无效 JSON: {line[:60]}")

    print(f"按 id 去重后: {len(seen)} 条")

    # 3. 过滤掉引用不存在图片的记录
    valid: list[dict] = []
    missing_images: list[str] = []
    for rec in seen.values():
        img_path = ROOT / rec["image_path"]
        if img_path.exists():
            valid.append(rec)
        else:
            missing_images.append(rec["image_path"])
    print(f"图片存在: {len(valid)} 条, 缺失: {len(missing_images)} 条")

    # 4. 找出孤儿图片（在 IMAGES_DIR 但 JSONL 不引用）
    referenced = {ROOT / rec["image_path"] for rec in valid}
    orphans: list[Path] = []
    if IMAGES_DIR.exists():
        for img in IMAGES_DIR.iterdir():
            if img.is_file() and img not in referenced:
                orphans.append(img)

    # 5. 报告
    print("\n=== 清理计划 ===")
    print(f"  写入 {len(valid)} 条记录到 labels.jsonl")
    print(f"  删除 {len(orphans)} 个孤儿图片")
    if missing_images:
        print(f"  跳过 {len(missing_images)} 条引用缺失图片的记录")

    # 6. 确认
    if not valid and not orphans:
        print("\n✅ 没有需要清理的")
        return

    resp = input("\n确认执行？(yes/no): ").strip().lower()
    if resp != "yes":
        print("❌ 已取消")
        return

    # 7. 写 JSONL（覆盖）
    with LABELS_FILE.open("w", encoding="utf-8") as f:
        for rec in valid:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"✅ labels.jsonl 已重写 ({len(valid)} 条)")

    # 8. 删孤儿图片
    for img in orphans:
        img.unlink()
    print(f"✅ 删除了 {len(orphans)} 个孤儿图片")

    print("\n🎉 清理完成！")


if __name__ == "__main__":
    main()
