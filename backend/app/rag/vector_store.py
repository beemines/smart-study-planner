from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional

# Optional real dense embedding + FAISS backend (BAAI/bge-small-zh-v1.5)
# Automatically falls back to fast character-ngram TF-IDF cosine similarity if not downloaded yet.
try:
    import numpy as np
except ImportError:
    np = None  # type: ignore


@dataclass
class SyllabusChunk:
    doc_id: str
    filename: str
    course: str
    text: str


DEFAULT_SYLLABI = [
    (
        "doc_dl_default",
        "深度学习期末复习大纲.md",
        "深度学习",
        """# 深度学习期末复习大纲
## 第2章 反向传播与优化
重点掌握计算图中的反向传播梯度流、链式法则手算推导、激活函数（ReLU/Sigmoid）梯度消失成因及权重初始化策略。
## 第4章 卷积神经网络 (CNN)
必考卷积输出特征图尺寸计算、感受野分析、VGG 3x3 小卷积核堆叠思想与 ResNet 残差跳跃连接解决网络退化问题。
## 第6章 Transformer 与自注意力机制
手写 Scaled Dot-Product Attention 公式，理解 Multi-Head Attention、位置编码与 LayerNorm 的作用。
## 附录 综合真题与正则化
综合计算题集中在参数量统计、交叉熵损失求导、Dropout/Weight Decay 防过拟合及训练/验证曲线诊断。
""",
    ),
    (
        "doc_os_default",
        "操作系统核心考点.md",
        "操作系统",
        """# 操作系统期末复习核心考点
## 第3章 进程调度与同步互斥
对比 FCFS / SJF / RR 时间片轮转及多级反馈队列，熟练使用 PV 信号量解决生产者-消费者与读者-写者经典问题。
## 第4章 死锁处理与银行家算法
掌握死锁四个必要条件，必考银行家算法安全性序列手算，理解预防、避免、检测与解除死锁的工程权衡。
## 第5章 虚拟内存与页面置换
重点计算多级页表逻辑地址到物理地址翻译、TLB 命中率及 OPT / LRU / Clock 页面置换缺页率对比。
## 第6章 文件系统与磁盘调度
掌握 Unix inode 直接/间接索引块最大文件寻址计算，以及 SSTF / SCAN / C-SCAN 磁盘寻道距离计算。
""",
    ),
]


def chunk_text(text: str, max_chars: int = 240) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n(?=#)|\n{2,}", text) if p.strip()]
    chunks: list[str] = []
    for para in paragraphs:
        if len(para) <= max_chars:
            chunks.append(para)
        else:
            for i in range(0, len(para), max_chars):
                part = para[i : i + max_chars].strip()
                if part:
                    chunks.append(part)
    return chunks or [text.strip()]


def _char_ngrams(text: str) -> dict[str, float]:
    clean = re.sub(r"\s+", "", text.lower())
    counts: dict[str, float] = {}
    for n in (2, 3):
        for i in range(max(0, len(clean) - n + 1)):
            g = clean[i : i + n]
            counts[g] = counts.get(g, 0.0) + 1.0
    return counts


def _cosine_dict(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return round(dot / (na * nb), 3) if na and nb else 0.0


class SyllabusVectorStore:
    """
    Hybrid syllabus vector store:
    - Uses local `BAAI/bge-small-zh-v1.5` + FAISS when `ENABLE_LOCAL_BGE=1` and dependencies exist.
    - Otherwise uses fast local character n-gram vector cosine similarity for zero-latency boot.
    """

    def __init__(self, use_bge: bool = False, shared_embedder=None) -> None:
        self.chunks: list[SyllabusChunk] = []
        self._ngram_vecs: list[dict[str, float]] = []
        self._use_bge = use_bge
        self._embedder = shared_embedder
        self._dense_matrix = None
        self._faiss_index = None

        if use_bge and self._embedder is None:
            self._try_init_bge()

    def _try_init_bge(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer("BAAI/bge-small-zh-v1.5")
            self._use_bge = True
        except Exception:
            self._embedder = None
            self._use_bge = False

    def add_document(self, doc_id: str, filename: str, course: str, text: str) -> int:
        # Remove old chunks of same doc_id
        kept = [(c, v) for c, v in zip(self.chunks, self._ngram_vecs) if c.doc_id != doc_id]
        self.chunks = [c for c, _ in kept]
        self._ngram_vecs = [v for _, v in kept]

        pieces = chunk_text(text)
        for p in pieces:
            self.chunks.append(SyllabusChunk(doc_id=doc_id, filename=filename, course=course, text=p))
            self._ngram_vecs.append(_char_ngrams(p))

        if self._use_bge and self._embedder is not None:
            self._rebuild_faiss()
        return len(pieces)

    def _rebuild_faiss(self) -> None:
        if not self.chunks or self._embedder is None or np is None:
            return
        embs = self._embedder.encode([c.text for c in self.chunks], normalize_embeddings=True)
        self._dense_matrix = np.asarray(embs, dtype="float32")
        try:
            import faiss

            index = faiss.IndexFlatIP(self._dense_matrix.shape[1])
            index.add(self._dense_matrix)
            self._faiss_index = index
        except Exception:
            self._faiss_index = None

    def search(
        self,
        query: str,
        course: Optional[str] = None,
        active_doc_ids: Optional[list[str]] = None,
        top_k: int = 3,
    ) -> list[dict]:
        if not self.chunks:
            return []

        if self._use_bge and self._embedder is not None and self._dense_matrix is not None and np is not None:
            q_emb = np.asarray(self._embedder.encode([query], normalize_embeddings=True), dtype="float32")
            scores = (self._dense_matrix @ q_emb.T).squeeze(-1).tolist()
        else:
            q_vec = _char_ngrams(query)
            scores = [_cosine_dict(q_vec, v) for v in self._ngram_vecs]

        ranked = []
        q_lower = query.lower()
        for chunk, sc in zip(self.chunks, scores):
            if active_doc_ids is not None and chunk.doc_id not in active_doc_ids:
                continue
            raw_sc = float(sc)
            # Determine whether this chunk's course/filename explicitly matches the query or target course
            c_lower = (chunk.course or "").lower()
            fn_lower = (chunk.filename or "").lower()
            generic_courses = {"", "通用", "上传考纲", "自定义", "其他", "综合复习"}
            course_match = bool(
                (course and c_lower and (course.lower() in c_lower or c_lower in course.lower()))
                or (c_lower and len(c_lower) >= 2 and c_lower in q_lower)
                or (fn_lower and len(fn_lower) >= 4 and fn_lower.split(".")[0] in q_lower)
            )
            if course_match:
                if self._use_bge and raw_sc < 0.58:
                    continue
                if not self._use_bge and raw_sc < 0.10:
                    continue
                adj_sc = raw_sc + 0.08
            else:
                # Hard subject isolation: when both the query's target course and the chunk's own course
                # are explicitly known and different (e.g., 深度学习 vs 操作系统), strictly reject!
                if (
                    course
                    and course.strip().lower() not in generic_courses
                    and c_lower not in generic_courses
                ):
                    continue
                # Strict high-similarity bar for untagged/generic cross-course chunks (blocks 0.71/0.72 leakage)
                if self._use_bge and raw_sc < 0.76:
                    continue
                if not self._use_bge and raw_sc < 0.35:
                    continue
                adj_sc = raw_sc

            norm_score = round(min(0.97, max(0.52, adj_sc if self._use_bge else 0.55 + adj_sc * 0.42)), 2)
            ranked.append(
                {
                    "doc_id": chunk.doc_id,
                    "source": chunk.filename,
                    "course": chunk.course,
                    "text": chunk.text,
                    "similarity": norm_score,
                }
            )

        ranked.sort(key=lambda x: x["similarity"], reverse=True)
        return ranked[:top_k]

    @property
    def backend_name(self) -> str:
        if self._use_bge and self._faiss_index is not None:
            return "BAAI/bge-small-zh-v1.5 + FAISS"
        if self._use_bge:
            return "BAAI/bge-small-zh-v1.5 (Dense)"
        return "Lightweight Local Vectorizer (可一键切 BGE+FAISS)"
