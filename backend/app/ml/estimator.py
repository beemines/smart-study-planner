from __future__ import annotations

from pathlib import Path
from typing import Literal

Difficulty = Literal["easy", "medium", "hard"]

ARTIFACT_PATH = Path(__file__).resolve().parents[2] / "ml_training" / "artifacts" / "task_estimator.pth"


class TaskEstimatorService:
    """
    Loads the PyTorch multi-task MLP (`task_estimator.pth`, trained on Colab Pro or local RTX 4060)
    to predict task difficulty (easy/medium/hard) and estimated study hours.
    Falls back cleanly to a deterministic domain heuristic before the weights are trained.
    """

    def __init__(self, weights_path: Path = ARTIFACT_PATH) -> None:
        self.weights_path = weights_path
        self.model = None
        self.embedder = None
        self.using_pytorch = False
        self._try_load()

    def _try_load(self) -> None:
        if not self.weights_path.exists():
            return
        try:
            import torch
            import torch.nn as nn
            from sentence_transformers import SentenceTransformer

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

                def forward(self, x):
                    h = self.backbone(x)
                    return self.diff_head(h), self.hour_head(h).squeeze(-1)

            ckpt = torch.load(str(self.weights_path), map_location="cpu")
            in_dim = int(ckpt.get("in_dim", 512))
            net = TaskEstimatorNet(in_dim=in_dim)
            net.load_state_dict(ckpt["state_dict"])
            net.eval()

            self.embedder = SentenceTransformer(ckpt.get("encoder", "BAAI/bge-small-zh-v1.5"))
            self.model = net
            self.using_pytorch = True
        except Exception:
            self.model = None
            self.using_pytorch = False

    def predict(self, task_text: str) -> tuple[Difficulty, float, float]:
        if self.using_pytorch and self.model is not None and self.embedder is not None:
            import torch

            with torch.no_grad():
                emb = self.embedder.encode([task_text], normalize_embeddings=True)
                x = torch.tensor(emb, dtype=torch.float32)
                logits, hours_pred = self.model(x)
                probs = torch.softmax(logits, dim=-1)[0]
                diff_idx = int(torch.argmax(probs).item())
                conf = round(float(probs[diff_idx].item()), 2)
                diff: Difficulty = ["easy", "medium", "hard"][diff_idx]  # type: ignore
                # Snap predicted hours to nearest 0.5h in [0.5, 4.0]
                hrs = max(0.5, min(4.0, round(float(hours_pred[0].item()) * 2) / 2))
                return diff, hrs, conf

        # Domain heuristic fallback before Colab Pro .pth is placed in ml_training/artifacts/
        t = task_text.lower()
        hard_kw = ["transformer", "cnn", "resnet", "真题", "模拟", "虚拟内存", "分页", "推导", "实验报告"]
        easy_kw = ["单词", "概念", "目录", "文件系统", "磁盘", "笔记", "回顾"]
        if any(k in t for k in hard_kw):
            return "hard", 2.0 if "真题" in t or "transformer" in t or "分页" in t else 2.5, 0.91
        if any(k in t for k in easy_kw):
            return "easy", 1.5, 0.87
        return "medium", 2.0 if "算法" in t or "同步" in t or "实验" in t else 1.5, 0.89

    @property
    def status_label(self) -> str:
        return "PyTorch task_estimator.pth (已加载)" if self.using_pytorch else "Heuristic Fallback (放入 .pth 自动切换 PyTorch)"
