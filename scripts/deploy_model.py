"""一键部署：export → verify → 复制到 web/frontend/public/。

不做重新训练（训练是独立步骤，参见 scripts/train_mnist.py）。
用法：
    PYTHONPATH=src python scripts/deploy_model.py

默认：
    输入: outputs/checkpoints/mnist/best.pt
    复制到: web/frontend/public/models/mnist/

会复制三个文件：
    - model.onnx        (图结构)
    - model.onnx.data   (外置权重)
    - labels.json       (标签表)
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    """跑子命令，失败立即终止。"""
    print("▶", " ".join(cmd))
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode:
        sys.exit(result.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="部署 ONNX 模型到前端 public")
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "outputs/checkpoints/mnist",
        help="模型目录（默认 outputs/checkpoints/mnist/）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "web/frontend/public/models/mnist",
        help="前端 public 目标目录（默认 web/frontend/public/models/mnist/）",
    )
    args = parser.parse_args()

    ckpt = args.input / "best.pt"
    onnx = args.input / "model.onnx"
    if not ckpt.exists():
        print(f"❌ 找不到 {ckpt}，先跑 train_mnist.py")
        sys.exit(1)

    # 1. export ONNX + labels.json
    run(
        [
            "python",
            str(ROOT / "scripts" / "export_onnx.py"),
            "--input",
            str(ckpt),
            "--output",
            str(onnx),
        ]
    )

    # 2. parity check（保证前端拿到的 ONNX 跟 PyTorch 一致）
    run(["python", str(ROOT / "scripts" / "verify_onnx.py")])

    # 3. 复制到前端 public（前端代码 fetch /models/mnist/... 用的就是这里）
    args.output.mkdir(parents=True, exist_ok=True)
    copied = []
    for fname in ("model.onnx", "model.onnx.data", "labels.json"):
        src = args.input / fname
        if not src.exists():
            print(f"⚠️  跳过缺失文件: {src}")
            continue
        shutil.copy2(src, args.output / fname)
        copied.append(fname)

    print(f"\n✅ 部署完成：{args.output}")
    for f in copied:
        size_kb = (args.output / f).stat().st_size / 1024
        print(f"   {f:20s} {size_kb:>8.1f} KB")


if __name__ == "__main__":
    main()