"""一键部署模型：SavedModel 导出 + TF.js 转换。

用法：
    PYTHONPATH=src python scripts/deploy_model.py
    PYTHONPATH=src python scripts/deploy_model.py --input outputs/checkpoints/mnist/final.keras
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    """执行命令，失败抛错。"""
    print(f"▶ {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        sys.exit(result.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="一键部署模型到 TF.js")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/checkpoints/mnist/best.keras"),
        help="输入 .keras 模型",
    )
    args = parser.parse_args()

    # 1. 导出 SavedModel
    run([
        "python",
        str(ROOT / "scripts" / "export_savedmodel.py"),
        "--input", str(args.input),
    ])

    # 2. 转换到 TF.js
    run([
        "python",
        "-m", "math_formula_recognition.export.tfjs_converter",
    ])

    print("\n🎉 部署完成！刷新浏览器即可用新模型")


if __name__ == "__main__":
    main()
