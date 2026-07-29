"""手写 Trainer：hand-rolled training loop with checkpoint + early stopping。

不依赖 PyTorch Lightning / ignite 等框架，~80 行覆盖典型小模型训练需求。
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, random_split


@dataclass
class TrainerConfig:
    epochs: int = 10
    batch_size: int = 128
    lr: float = 1e-3
    val_split: float = 0.1
    patience: int = 3
    ckpt_dir: Path = Path("outputs/checkpoints/mnist")
    device: str = "cpu"
    seed: int = 42
    history: list[dict] = field(default_factory=list)


class Trainer:
    """小模型训练循环（train / val / ckpt / early stop）。"""

    def __init__(
        self,
        model: torch.nn.Module,
        train_dataset: Dataset,
        cfg: TrainerConfig,
    ) -> None:
        torch.manual_seed(cfg.seed)
        self.cfg = cfg
        self.model = model.to(cfg.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)
        self.loss_fn = torch.nn.CrossEntropyLoss()

        n_total = len(train_dataset)
        n_val = int(n_total * cfg.val_split)
        n_train = n_total - n_val
        gen = torch.Generator().manual_seed(cfg.seed)
        self.train_ds, self.val_ds = random_split(
            train_dataset, [n_train, n_val], generator=gen
        )

        self.best_acc: float = -1.0
        self.bad_epochs: int = 0

    def _step(
        self, loader: DataLoader, train: bool
    ) -> tuple[float, float]:
        """返回 (avg_loss, accuracy)。"""
        self.model.train(train)
        ctx = nullcontext()
        if not train:
            ctx = torch.no_grad()
        total_loss, total_correct, total = 0.0, 0, 0
        with ctx:
            for x, y in loader:
                x = x.to(self.cfg.device)
                y = y.to(self.cfg.device)
                if train:
                    self.opt.zero_grad()
                logits = self.model(x)
                loss = self.loss_fn(logits, y)
                if train:
                    loss.backward()
                    self.opt.step()
                total_loss += loss.item() * x.size(0)
                total_correct += (logits.argmax(1) == y).sum().item()
                total += x.size(0)
        return total_loss / total, total_correct / total

    def fit(self) -> Path:
        cfg = self.cfg
        cfg.ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_path = cfg.ckpt_dir / "best.pt"
        train_loader = DataLoader(
            self.train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=0,
        )
        val_loader = DataLoader(
            self.val_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=0,
        )

        epoch = 0
        for epoch in range(1, cfg.epochs + 1):
            tl, ta = self._step(train_loader, train=True)
            vl, va = self._step(val_loader, train=False)
            cfg.history.append(
                {
                    "epoch": epoch,
                    "train_loss": tl,
                    "train_acc": ta,
                    "val_loss": vl,
                    "val_acc": va,
                }
            )
            improved = va > self.best_acc
            if improved:
                self.best_acc = va
                self.bad_epochs = 0
                torch.save(
                    {
                        "model": self.model.state_dict(),
                        "epoch": epoch,
                        "val_acc": va,
                    },
                    best_path,
                )
            else:
                self.bad_epochs += 1
                if self.bad_epochs >= cfg.patience:
                    print(
                        f"EarlyStopping at epoch {epoch} "
                        f"(best val_acc={self.best_acc:.4f})"
                    )
                    break
            print(
                f"epoch {epoch:02d}  "
                f"train_loss={tl:.4f} train_acc={ta:.4f}  "
                f"val_loss={vl:.4f} val_acc={va:.4f}  "
                f"{'*' if improved else ''}"
            )

        # 保存 final 快照（即使是 early stop 也存当前权重，便于排查）
        torch.save(
            {
                "model": self.model.state_dict(),
                "epoch": epoch,
                "val_acc": self.best_acc,
            },
            cfg.ckpt_dir / "final.pt",
        )
        return best_path


def evaluate(
    model: torch.nn.Module,
    dataset: Dataset,
    *,
    batch_size: int = 256,
    device: str = "cpu",
) -> tuple[float, float]:
    """在 dataset 上算 (avg_loss, accuracy)。"""
    model = model.to(device).eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    loss_fn = torch.nn.CrossEntropyLoss()
    total_loss, total_correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            total_loss += loss_fn(logits, y).item() * x.size(0)
            total_correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)
    return total_loss / total, total_correct / total