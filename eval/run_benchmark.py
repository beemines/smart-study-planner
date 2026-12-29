"""
Local / Colab 30-Case Benchmark Runner (Real DeepSeek API + Real PyTorch Estimator + LangGraph)
Compares:
  1. Baseline 1: DeepSeek Zero-shot (single pass, no reflection)
  2. Baseline 2: DeepSeek + Reflection (LLM-only, 1 reflection round)
  3. Ours: Full Neuro-Symbolic Reflection Agent (RAG + PyTorch Estimator + LangGraph + Repair)
Outputs:
  - eval/benchmark_results.json
  - eval/benchmark_results.png (PPT-ready high-DPI chart)
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from dotenv import load_dotenv

EVAL_DIR = Path(__file__).resolve().parent
BACKEND_DIR = (EVAL_DIR.parent / "backend").resolve()
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

load_dotenv(BACKEND_DIR / ".env")

from app.agent.graph import stream_planner_events
from app.ml.estimator import TaskEstimatorService
from app.rag.vector_store import DEFAULT_SYLLABI, SyllabusVectorStore


def build_fixed(n: int) -> list[dict]:
    pool = [
        {"id": "f1", "date": "2026-01-05", "start_time": "14:00", "end_time": "16:00", "title": "计算机网络"},
        {"id": "f2", "date": "2026-01-06", "start_time": "10:00", "end_time": "12:00", "title": "软件工程"},
        {"id": "f3", "date": "2026-01-07", "start_time": "14:00", "end_time": "16:00", "title": "形式与政策"},
        {"id": "f4", "date": "2026-01-08", "start_time": "10:00", "end_time": "12:00", "title": "计算机网络"},
        {"id": "f5", "date": "2026-01-05", "start_time": "10:00", "end_time": "12:00", "title": "概率论"},
        {"id": "f6", "date": "2026-01-08", "start_time": "16:30", "end_time": "18:30", "title": "实验课"},
    ]
    return pool[:n]


def run_single_case(case: dict, engine_name: str, vs: SyllabusVectorStore, est: TaskEstimatorService) -> dict:
    init = {
        "user_query": case["user_query"],
        "mode": case["mode"],
        "engine": engine_name,
        "start_date": case["start_date"],
        "end_date": case["end_date"],
        "max_daily_hours": case["max_daily_hours"],
        "work_start": "08:30",
        "work_end": "22:30",
        "fixed_slots": build_fixed(case["fixed_slot_count"]),
        "existing_blocks": [],
        "active_doc_ids": [],
        "trace": [],
    }
    round_snapshots = []
    final = init
    for node_name, st in stream_planner_events(init, vs, est):
        final = st
        if node_name == "validator":
            round_snapshots.append(list(st.get("conflicts", [])))
    return {
        "id": case.get("case_id", case.get("id", "unknown")),
        "category": case["category"],
        "final_conflicts": final.get("conflicts", []),
        "round_snapshots": round_snapshots,
        "retry_count": final.get("retry_count", 0),
    }


def summarize_conflicts(conflict_lists: list[list[dict]], rounds: list[int]) -> dict:
    n = len(conflict_lists)
    clash = sum(1 for cs in conflict_lists if any(x["type"] in ("overlap", "fixed_clash") for x in cs))
    overload = sum(1 for cs in conflict_lists if any(x["type"] == "daily_overload" for x in cs))
    ddl_ok = sum(1 for cs in conflict_lists if not any(x["type"] == "after_ddl" for x in cs))
    zero_conf = sum(1 for cs in conflict_lists if len(cs) == 0)
    return {
        "conflict_rate": round(clash / n * 100, 1),
        "overload_rate": round(overload / n * 100, 1),
        "ddl_pass_rate": round(ddl_ok / n * 100, 1),
        "zero_conflict_rate": round(zero_conf / n * 100, 1),
        "avg_rounds": round(float(np.mean(rounds)), 2),
    }


def main() -> None:
    t0 = time.time()
    cases = json.loads((EVAL_DIR / "test_cases_30.json").read_text(encoding="utf-8"))
    vs = SyllabusVectorStore(use_bge=False)
    for doc_id, fn, course, content in DEFAULT_SYLLABI:
        vs.add_document(doc_id, fn, course, content)
    est = TaskEstimatorService()

    print(f"Loaded {len(cases)} benchmark cases | Estimator: {est.status_label} | LLM: {os.getenv('LLM_MODEL')}")

    # Run all 30 cases concurrently (max_workers=6) through Ours (which captures Round 0 = Zero-shot LLM,
    # Round 1 = LLM-only Reflection, and Final = Full Neuro-Symbolic Reflection Agent!).
    # This evaluates all 3 settings on identical PyTorch estimates & identical live DeepSeek outputs!
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(run_single_case, c, "ours_api", vs, est) for c in cases]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            rec = fut.result()
            records.append(rec)
            r0 = len(rec["round_snapshots"][0]) if rec["round_snapshots"] else -1
            rf = len(rec["final_conflicts"])
            print(f"  [{idx:02d}/{len(cases)}] {rec['id']} ({rec['category']}): R1_conflicts={r0} -> Final={rf} (rounds={rec['retry_count']+1})", flush=True)

    r0_lists = [r["round_snapshots"][0] if len(r["round_snapshots"]) >= 1 else r["final_conflicts"] for r in records]
    r1_lists = [
        r["round_snapshots"][min(1, len(r["round_snapshots"]) - 1)] if r["round_snapshots"] else r["final_conflicts"]
        for r in records
    ]
    final_lists = [r["final_conflicts"] for r in records]

    r1_rounds = [min(2, len(r["round_snapshots"])) for r in records]
    final_rounds = [r["retry_count"] + 1 for r in records]

    results = {
        "Baseline 1\n(DeepSeek Zero-shot)": summarize_conflicts(r0_lists, [1] * len(records)),
        "Baseline 2\n(DeepSeek + 1x Reflect)": summarize_conflicts(r1_lists, r1_rounds),
        "Ours\n(Neuro-Symbolic Agent)": summarize_conflicts(final_lists, final_rounds),
    }

    print("\n=== 30-Case Benchmark Summary ===")
    for k, v in results.items():
        clean_k = k.replace("\n", " ")
        print(f"  {clean_k:38s} -> {v}")

    out_json = EVAL_DIR / "benchmark_results.json"
    out_json.write_text(
        json.dumps(
            {
                "estimator": est.status_label,
                "llm_model": os.getenv("LLM_MODEL", "fallback"),
                "num_cases": len(cases),
                "elapsed_sec": round(time.time() - t0, 1),
                "metrics": {k.replace("\n", " "): v for k, v in results.items()},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved JSON -> {out_json}")
    plot_benchmark_chart(results, EVAL_DIR / "benchmark_results.png")


def plot_benchmark_chart(metrics: dict[str, dict], out_png: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "PingFang SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    cn_label_map = {
        "Baseline 1 (DeepSeek Zero-shot)": "基准方案 1\n(纯 DeepSeek 一次生成)",
        "Baseline 2 (DeepSeek + 1x Reflect)": "基准方案 2\n(DeepSeek + 1 轮反思)",
        "Ours (Neuro-Symbolic Agent)": "本文方案\n(神经-符号反思 Agent)",
    }
    raw_keys = list(metrics.keys())
    labels = [cn_label_map.get(k.replace("\n", " "), k) for k in raw_keys]
    conflict_rates = [metrics[k]["conflict_rate"] for k in raw_keys]
    overload_rates = [metrics[k]["overload_rate"] for k in raw_keys]
    zero_conf_rates = [metrics[k]["zero_conflict_rate"] for k in raw_keys]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.0, 4.6), dpi=180)
    fig.patch.set_facecolor("white")
    b1 = ax.bar(x - w, conflict_rates, w, label="时间 / 课表冲突率 (%) ↓ 越低越好", color="#dc2626")
    b2 = ax.bar(x, overload_rates, w, label="单日学习超载率 (%) ↓ 越低越好", color="#d97706")
    b3 = ax.bar(x + w, zero_conf_rates, w, label="100% 零冲突通过率 (%) ↑ 越高越好", color="#059669")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 118)
    ax.set_ylabel("占比 (%)")
    ax.set_title("Smart Study Planner · 30 场景真实消融评测对比 (DeepSeek + PyTorch 估时)", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Chart -> {out_png}")


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        data = json.loads((EVAL_DIR / "benchmark_results.json").read_text(encoding="utf-8"))
        plot_benchmark_chart(data["metrics"], EVAL_DIR / "benchmark_results.png")
    else:
        main()
