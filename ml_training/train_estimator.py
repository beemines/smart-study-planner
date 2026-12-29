"""
PyTorch Multi-Task Study Task Estimator (`TaskEstimatorNet`)
------------------------------------------------------------
- Frozen Pretrained Encoder : BAAI/bge-small-zh-v1.5 (512-dim dense Chinese embedding)
- Trainable Multi-Task MLP  : 512 -> Linear(128) -> ReLU -> Dropout(0.2)
    1) Difficulty classification head (easy=0 / medium=1 / hard=2) -> CrossEntropyLoss
    2) Study duration regression head (0.5h - 4.0h)                -> SmoothL1Loss
- Strict Zero-Leakage Evaluation:
    * Train Set (10 courses) : used for backpropagation & weight updates
    * Val Set   (3 unseen courses) : used for checkpoint selection
    * Test Set  (3 unseen courses) : completely held-out final generalization benchmark
- Built-in Ablation Comparison:
    1) Linear Probe (no hidden layer, no ReLU)
    2) MLP w/o Dropout (dropout=0.0)
    3) Full Multi-Task MLP (ReLU + Dropout=0.2, Ours)

Runs in ~20s on local NVIDIA RTX 4060 GPU (or Colab Pro GPU).
Outputs:
  - ml_training/artifacts/task_estimator.pth
  - ml_training/artifacts/training_curves.png
  - ml_training/artifacts/estimator_metrics.json
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACT_DIR = BASE_DIR / "artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TaskEstimatorNet(nn.Module):
    """Production multi-task MLP matching `backend/app/ml/estimator.py`."""

    def __init__(self, in_dim: int = 512, dropout: float = 0.2) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.diff_head = nn.Linear(128, 3)
        self.hour_head = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        return self.diff_head(h), self.hour_head(h).squeeze(-1)


class LinearProbeNet(nn.Module):
    """Ablation baseline: direct linear projection without hidden layer or ReLU."""

    def __init__(self, in_dim: int = 512) -> None:
        super().__init__()
        self.diff_head = nn.Linear(in_dim, 3)
        self.hour_head = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.diff_head(x), self.hour_head(x).squeeze(-1)


def load_split(csv_path: Path) -> tuple[list[str], list[str], list[int], list[float]]:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset split not found: {csv_path}. Run `python ml_training/generate_dataset.py` first."
        )
    courses, texts, diffs, hours = [], [], [], []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            courses.append(row["course"].strip())
            texts.append(row["task_text"].strip())
            diffs.append(int(row["difficulty"]))
            hours.append(float(row["hours"]))
    return courses, texts, diffs, hours


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    ce_loss: nn.Module,
    reg_loss: nn.Module,
) -> dict[str, float]:
    model.eval()
    total_loss, correct, mae_sum, n = 0.0, 0, 0.0, 0
    for bx, bd, bh in loader:
        bx, bd, bh = bx.to(device), bd.to(device), bh.to(device)
        logits, h_pred = model(bx)
        loss = ce_loss(logits, bd) + reg_loss(h_pred, bh)
        bs = len(bx)
        total_loss += loss.item() * bs
        correct += (logits.argmax(dim=-1) == bd).sum().item()
        mae_sum += (h_pred - bh).abs().sum().item()
        n += bs
    return {
        "loss": round(total_loss / n, 4),
        "acc": round(correct / n * 100.0, 2),
        "mae": round(mae_sum / n, 3),
    }


def run_experiment(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int = 30,
    lr: float = 2e-3,
    weight_decay: float = 1e-3,
    save_path: Path | None = None,
    encoder_name: str = "BAAI/bge-small-zh-v1.5",
    in_dim: int = 512,
) -> dict:
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    ce_loss = nn.CrossEntropyLoss()
    reg_loss = nn.SmoothL1Loss()

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "train_mae": [],
        "val_mae": [],
    }
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 1

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, tr_correct, tr_mae, tr_n = 0.0, 0, 0.0, 0
        for bx, bd, bh in train_loader:
            bx, bd, bh = bx.to(device), bd.to(device), bh.to(device)
            optimizer.zero_grad()
            logits, h_pred = model(bx)
            loss = ce_loss(logits, bd) + reg_loss(h_pred, bh)
            loss.backward()
            optimizer.step()

            bs = len(bx)
            tr_loss += loss.item() * bs
            tr_correct += (logits.argmax(dim=-1) == bd).sum().item()
            tr_mae += (h_pred - bh).abs().sum().item()
            tr_n += bs

        val_metrics = evaluate_model(model, val_loader, device, ce_loss, reg_loss)
        history["train_loss"].append(round(tr_loss / tr_n, 4))
        history["train_acc"].append(round(tr_correct / tr_n * 100.0, 2))
        history["train_mae"].append(round(tr_mae / tr_n, 3))
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["acc"])
        history["val_mae"].append(val_metrics["mae"])

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if save_path is not None and (ep == 1 or ep % 5 == 0 or ep == epochs):
            print(
                f"Epoch [{ep:02d}/{epochs}] "
                f"TrainLoss={history['train_loss'][-1]:.4f} ValLoss={val_metrics['loss']:.4f} | "
                f"TrainAcc={history['train_acc'][-1]:.1f}% ValAcc={val_metrics['acc']:.1f}% | "
                f"ValMAE={val_metrics['mae']:.2f}h"
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    best_val = evaluate_model(model, val_loader, device, ce_loss, reg_loss)
    test_metrics = evaluate_model(model, test_loader, device, ce_loss, reg_loss)

    if save_path is not None:
        torch.save(
            {"in_dim": in_dim, "encoder": encoder_name, "state_dict": best_state},
            save_path,
        )
        print(f"Saved best production checkpoint (epoch {best_epoch}) -> {save_path}")

    print(
        f"[{name}] BestEpoch={best_epoch:02d} | "
        f"ValAcc={best_val['acc']:.2f}%, ValMAE={best_val['mae']:.3f}h | "
        f"UnseenTestAcc={test_metrics['acc']:.2f}%, UnseenTestMAE={test_metrics['mae']:.3f}h"
    )
    return {
        "name": name,
        "best_epoch": best_epoch,
        "val": best_val,
        "test": test_metrics,
        "history": history,
    }


def train(epochs: int = 30, batch_size: int = 32, lr: float = 2e-3) -> None:
    set_seed(SEED)

    tr_courses, tr_texts, tr_diffs, tr_hours = load_split(DATA_DIR / "study_tasks_train.csv")
    va_courses, va_texts, va_diffs, va_hours = load_split(DATA_DIR / "study_tasks_val.csv")
    te_courses, te_texts, te_diffs, te_hours = load_split(DATA_DIR / "study_tasks_test.csv")

    # Strict anti-leakage verification assertions
    assert set(tr_courses).isdisjoint(set(va_courses)), "Course leakage between Train and Val!"
    assert set(tr_courses).isdisjoint(set(te_courses)), "Course leakage between Train and Test!"
    assert set(va_courses).isdisjoint(set(te_courses)), "Course leakage between Val and Test!"
    assert set(tr_texts).isdisjoint(set(va_texts)) and set(tr_texts).isdisjoint(set(te_texts)), "Text leakage!"

    print(
        f"Loaded strict zero-leakage splits: "
        f"Train={len(tr_texts)} ({len(set(tr_courses))} courses), "
        f"Val={len(va_texts)} ({len(set(va_courses))} unseen courses), "
        f"Test={len(te_texts)} ({len(set(te_courses))} unseen courses)"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")

    from sentence_transformers import SentenceTransformer

    encoder_name = "BAAI/bge-small-zh-v1.5"
    print(f"Extracting frozen dense embeddings via {encoder_name} ...")
    embedder = SentenceTransformer(encoder_name, device=str(device))

    X_tr = torch.tensor(embedder.encode(tr_texts, normalize_embeddings=True, show_progress_bar=False), dtype=torch.float32)
    X_va = torch.tensor(embedder.encode(va_texts, normalize_embeddings=True, show_progress_bar=False), dtype=torch.float32)
    X_te = torch.tensor(embedder.encode(te_texts, normalize_embeddings=True, show_progress_bar=False), dtype=torch.float32)

    train_loader = DataLoader(
        TensorDataset(X_tr, torch.tensor(tr_diffs, dtype=torch.long), torch.tensor(tr_hours, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(X_va, torch.tensor(va_diffs, dtype=torch.long), torch.tensor(va_hours, dtype=torch.float32)),
        batch_size=batch_size,
    )
    test_loader = DataLoader(
        TensorDataset(X_te, torch.tensor(te_diffs, dtype=torch.long), torch.tensor(te_hours, dtype=torch.float32)),
        batch_size=batch_size,
    )

    in_dim = int(X_tr.shape[1])
    save_path = ARTIFACT_DIR / "task_estimator.pth"

    print("\n=== Ablation 1: Linear Probe (no hidden layer / no ReLU) ===")
    set_seed(SEED)
    res_linear = run_experiment(
        "Linear Probe",
        LinearProbeNet(in_dim=in_dim),
        train_loader,
        val_loader,
        test_loader,
        device,
        epochs=epochs,
        lr=lr,
        in_dim=in_dim,
    )

    print("\n=== Ablation 2: Multi-Task MLP w/o Dropout ===")
    set_seed(SEED)
    res_nodrop = run_experiment(
        "MLP (No Dropout)",
        TaskEstimatorNet(in_dim=in_dim, dropout=0.0),
        train_loader,
        val_loader,
        test_loader,
        device,
        epochs=epochs,
        lr=lr,
        in_dim=in_dim,
    )

    print("\n=== Main Model: Multi-Task MLP (ReLU + Dropout 0.2, Ours) ===")
    set_seed(SEED)
    res_ours = run_experiment(
        "Multi-Task MLP (Ours)",
        TaskEstimatorNet(in_dim=in_dim, dropout=0.2),
        train_loader,
        val_loader,
        test_loader,
        device,
        epochs=epochs,
        lr=lr,
        save_path=save_path,
        encoder_name=encoder_name,
        in_dim=in_dim,
    )

    # Save structured metrics for README & defense slides
    summary = {
        "encoder": encoder_name,
        "device": str(device),
        "splits": {
            "train": {"samples": len(tr_texts), "courses": sorted(set(tr_courses))},
            "val": {"samples": len(va_texts), "courses": sorted(set(va_courses))},
            "test": {"samples": len(te_texts), "courses": sorted(set(te_courses))},
        },
        "zero_leakage_verified": True,
        "ablations": [
            {k: v for k, v in r.items() if k != "history"}
            for r in (res_linear, res_nodrop, res_ours)
        ],
    }
    metrics_path = ARTIFACT_DIR / "estimator_metrics.json"
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved metrics summary -> {metrics_path}")

    # Plot publication-grade 3-panel curves (Chinese labels) for README & PPT
    hist = res_ours["history"]
    xs = list(range(1, epochs + 1))

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "PingFang SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel 1: Multi-Task Loss
    axes[0].plot(xs, hist["train_loss"], label="训练集损失 (Train Loss)", color="#2563eb", linewidth=2.0)
    axes[0].plot(xs, hist["val_loss"], label="未见学科验证损失 (Val Loss)", color="#f97316", linewidth=2.0)
    axes[0].axvline(
        res_ours["best_epoch"],
        color="#94a3b8",
        linestyle=":",
        linewidth=1.3,
        label=f"最优保存轮次 (第 {res_ours['best_epoch']} 轮)",
    )
    axes[0].set_title("多任务联合损失 (交叉熵 + SmoothL1)", fontweight="bold")
    axes[0].set_xlabel("训练轮次 (Epoch)")
    axes[0].set_ylabel("损失值 (Loss)")
    axes[0].legend(frameon=True, fontsize=8.5)
    axes[0].grid(alpha=0.25)

    # Panel 2: Difficulty Classification Accuracy
    axes[1].plot(xs, hist["train_acc"], label="训练集准确率", color="#93c5fd", linewidth=1.6, linestyle="--")
    axes[1].plot(xs, hist["val_acc"], label="未见学科验证集准确率", color="#059669", linewidth=2.2)
    axes[1].axhline(
        res_ours["test"]["acc"],
        color="#047857",
        linestyle=":",
        linewidth=1.6,
        label=f"独立未见测试集准确率 ({res_ours['test']['acc']:.1f}%)",
    )
    axes[1].set_title("任务难度三分类准确率", fontweight="bold")
    axes[1].set_xlabel("训练轮次 (Epoch)")
    axes[1].set_ylabel("准确率 (%)")
    axes[1].set_ylim(max(40, min(hist["val_acc"]) - 8), 102)
    axes[1].legend(frameon=True, fontsize=8.5, loc="lower right")
    axes[1].grid(alpha=0.25)

    # Panel 3: Study Duration MAE
    axes[2].plot(xs, hist["train_mae"], label="训练集平均误差", color="#fcd34d", linewidth=1.6, linestyle="--")
    axes[2].plot(xs, hist["val_mae"], label="未见学科验证集误差", color="#d97706", linewidth=2.2)
    axes[2].axhline(
        res_ours["test"]["mae"],
        color="#b45309",
        linestyle=":",
        linewidth=1.6,
        label=f"独立未见测试集误差 ({res_ours['test']['mae']:.2f}h)",
    )
    axes[2].set_title("学习时长预测平均绝对误差 (MAE)", fontweight="bold")
    axes[2].set_xlabel("训练轮次 (Epoch)")
    axes[2].set_ylabel("平均误差 (小时)")
    axes[2].legend(frameon=True, fontsize=8.5, loc="upper right")
    axes[2].grid(alpha=0.25)

    plt.tight_layout()
    curve_path = ARTIFACT_DIR / "training_curves.png"
    plt.savefig(curve_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved training curves -> {curve_path}")

    # Print concrete unseen sanity-check predictions
    net = TaskEstimatorNet(in_dim=in_dim, dropout=0.2).to(device)
    net.load_state_dict(torch.load(save_path, map_location=device)["state_dict"])
    net.eval()
    probe_samples = [
        "睡前20分钟速览编译原理第3章词法分析目录",
        "整理信号与系统拉普拉斯变换常用公式小抄",
        "完成编译原理LL(1)文法消左递归与FIRST/FOLLOW集计算题",
        "独立推导机器学习SVM对偶问题并手写SMO核心代码调试",
        "限时两小时完整刷完一套近三年信号与系统真题并逐题订正",
    ]
    print("\n=== Unseen Real-World Inference Sanity Check ===")
    embs = torch.tensor(embedder.encode(probe_samples, normalize_embeddings=True), dtype=torch.float32).to(device)
    with torch.no_grad():
        logits, h_preds = net(embs)
        probs = torch.softmax(logits, dim=-1)
        labels = ["easy", "medium", "hard"]
        for txt, p, hp in zip(probe_samples, probs, h_preds):
            idx = int(p.argmax().item())
            hrs = max(0.5, min(4.0, round(float(hp.item()) * 2) / 2))
            print(f"  [{labels[idx]:6s} | {hrs:.1f}h | conf={p[idx].item():.2f}] {txt}")


if __name__ == "__main__":
    train()
