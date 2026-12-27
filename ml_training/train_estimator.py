"""
Lightweight PyTorch Multi-Task Study Task Estimator (TaskEstimatorNet)
- Frozen pretrained encoder: BAAI/bge-small-zh-v1.5 (512-dim dense Chinese embedding)
- Trainable PyTorch 2-layer MLP with two heads:
    1) Difficulty classification head (easy=0 / medium=1 / hard=2) -> CrossEntropyLoss
    2) Study duration regression head (0.5h - 4.0h) -> SmoothL1Loss
- Runs in ~15 seconds on Colab Pro GPU (T4 / L4 / A100) or local RTX 4060!
- Saves weights to `ml_training/artifacts/task_estimator.pth` + plots `training_curves.png`.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent
DATA_CSV = BASE_DIR / "data" / "study_tasks.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def generate_seed_dataset(csv_path: Path, n_samples: int = 480) -> None:
    """Creates a realistic Chinese university study-task dataset if not already present."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    easy_templates = [
        ("背诵{n}个英语高频核心词汇", 0, 0.5),
        ("整理{course}第{ch}章课堂思维导图与笔记", 0, 1.0),
        ("速览{course}第{ch}章基础概念与名词解释", 0, 1.0),
        ("回顾{course}上周错题本中的选择题", 0, 1.0),
        ("通读{course}文件系统与磁盘调度基础定义", 0, 1.5),
    ]
    medium_templates = [
        ("复习{course}第{ch}章核心算法并完成课后习题", 1, 1.5),
        ("练习操作系统 PV 信号量与进程同步互斥经典题", 1, 2.0),
        ("手算死锁银行家算法安全性序列 5 道大题", 1, 2.0),
        ("编写{course}第{ch}章实验报告与代码调试", 1, 2.0),
        ("推导反向传播梯度流与链式法则计算图", 1, 1.5),
    ]
    hard_templates = [
        ("精读{course}第{ch}章并手写 Transformer 自注意力公式", 2, 2.5),
        ("完整刷完 1 套{course}往年期末真题并逐题订正", 2, 2.5),
        ("攻克 CNN 感受野、VGG/ResNet 结构与参数量综合计算", 2, 2.5),
        ("掌握虚拟内存多级页表地址翻译与 LRU/OPT 缺页率大题", 2, 2.5),
        ("实现{course}综合大作业核心模块并跑通端到端测试", 2, 3.0),
    ]
    courses = ["深度学习", "操作系统", "计算机网络", "数据结构", "数据库原理", "软件工程"]
    all_tpls = easy_templates + medium_templates + hard_templates

    rows = []
    for _ in range(n_samples):
        tpl, diff, base_h = random.choice(all_tpls)
        course = random.choice(courses)
        text = tpl.format(course=course, ch=random.randint(1, 9), n=random.choice([30, 50, 80]))
        noise = random.choice([-0.5, 0.0, 0.0, 0.5])
        hrs = max(0.5, min(4.0, round((base_h + noise) * 2) / 2))
        rows.append((text, diff, hrs))

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_text", "difficulty", "hours"])
        w.writerows(rows)
    print(f"Generated {len(rows)} study task samples at {csv_path}")


class TaskEstimatorNet(nn.Module):
    def __init__(self, in_dim: int = 512) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.diff_head = nn.Linear(128, 3)
        self.hour_head = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        return self.diff_head(h), self.hour_head(h).squeeze(-1)


def train(epochs: int = 25, batch_size: int = 32, lr: float = 2e-3) -> None:
    if not DATA_CSV.exists():
        generate_seed_dataset(DATA_CSV)

    texts, diffs, hours = [], [], []
    with open(DATA_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            texts.append(row["task_text"])
            diffs.append(int(row["difficulty"]))
            hours.append(float(row["hours"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")

    from sentence_transformers import SentenceTransformer

    encoder_name = "BAAI/bge-small-zh-v1.5"
    print(f"Extracting dense embeddings via {encoder_name} ...")
    embedder = SentenceTransformer(encoder_name, device=str(device))
    embs = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    X = torch.tensor(embs, dtype=torch.float32)
    y_diff = torch.tensor(diffs, dtype=torch.long)
    y_hour = torch.tensor(hours, dtype=torch.float32)

    perm = torch.randperm(len(X))
    split = int(len(X) * 0.8)
    tr_idx, va_idx = perm[:split], perm[split:]

    train_loader = DataLoader(TensorDataset(X[tr_idx], y_diff[tr_idx], y_hour[tr_idx]), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X[va_idx], y_diff[va_idx], y_hour[va_idx]), batch_size=batch_size)

    model = TaskEstimatorNet(in_dim=X.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ce_loss = nn.CrossEntropyLoss()
    reg_loss = nn.SmoothL1Loss()

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_mae": []}
    best_val_loss = float("inf")
    save_path = ARTIFACT_DIR / "task_estimator.pth"

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for bx, bd, bh in train_loader:
            bx, bd, bh = bx.to(device), bd.to(device), bh.to(device)
            optimizer.zero_grad()
            logits, h_pred = model(bx)
            loss = ce_loss(logits, bd) + reg_loss(h_pred, bh)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * len(bx)
        tr_loss /= len(tr_idx)

        model.eval()
        va_loss, correct, mae_sum = 0.0, 0, 0.0
        with torch.no_grad():
            for bx, bd, bh in val_loader:
                bx, bd, bh = bx.to(device), bd.to(device), bh.to(device)
                logits, h_pred = model(bx)
                loss = ce_loss(logits, bd) + reg_loss(h_pred, bh)
                va_loss += loss.item() * len(bx)
                correct += (logits.argmax(dim=-1) == bd).sum().item()
                mae_sum += (h_pred - bh).abs().sum().item()
        va_loss /= len(va_idx)
        va_acc = correct / len(va_idx)
        va_mae = mae_sum / len(va_idx)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc * 100)
        history["val_mae"].append(va_mae)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(
                {"in_dim": X.shape[1], "encoder": encoder_name, "state_dict": model.state_dict()},
                save_path,
            )

        if ep % 5 == 0 or ep == 1:
            print(f"Epoch [{ep:02d}/{epochs}] TrainLoss={tr_loss:.4f} | ValLoss={va_loss:.4f} | ValAcc={va_acc*100:.1f}% | ValMAE={va_mae:.2f}h")

    # Plot curves for PPT
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    xs = range(1, epochs + 1)
    axes[0].plot(xs, history["train_loss"], label="Train Loss")
    axes[0].plot(xs, history["val_loss"], label="Val Loss")
    axes[0].set_title("Multi-Task Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(xs, history["val_acc"], color="#059669", label="Val Difficulty Acc (%)")
    axes[1].set_title("Difficulty Classification Acc"); axes[1].legend(); axes[1].grid(alpha=0.3)

    axes[2].plot(xs, history["val_mae"], color="#d97706", label="Val Hours MAE (h)")
    axes[2].set_title("Duration Prediction MAE"); axes[2].legend(); axes[2].grid(alpha=0.3)

    plt.tight_layout()
    curve_path = ARTIFACT_DIR / "training_curves.png"
    plt.savefig(curve_path, dpi=180)
    print(f"Saved best model -> {save_path}")
    print(f"Saved training curves -> {curve_path}")


if __name__ == "__main__":
    train()
