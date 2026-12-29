"""
Generate a realistic, diverse, zero-leakage Chinese university study task dataset
using DeepSeek API across completely disjoint Train / Val / Test course groups.
Outputs:
  - ml_training/data/study_tasks_train.csv  (~450 rows, 10 courses)
  - ml_training/data/study_tasks_val.csv    (~105 rows, 3 held-out courses)
  - ml_training/data/study_tasks_test.csv   (~105 rows, 3 held-out courses)
"""

from __future__ import annotations

import concurrent.futures
import csv
import json
import os
import random
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

SEED = 42
random.seed(SEED)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "ml_training" / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(REPO_ROOT / "backend" / ".env")

API_KEY = os.getenv("LLM_API_KEY", "").strip()
BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1").strip()
MODEL = os.getenv("LLM_MODEL", "deepseek-chat").strip()

if not API_KEY:
    raise RuntimeError("Missing LLM_API_KEY in backend/.env")

# Strictly disjoint course groups to prevent course/template leakage across splits!
SPLIT_SPECS = {
    "train": [
        ("深度学习", 45),
        ("操作系统", 45),
        ("计算机网络", 45),
        ("数据结构", 45),
        ("数据库原理", 45),
        ("线性代数", 45),
        ("概率论与数理统计", 45),
        ("大学物理", 45),
        ("英语六级", 45),
        ("离散数学", 45),
    ],
    "val": [
        ("计算机组成原理", 36),
        ("软件工程", 36),
        ("高等数学", 36),
    ],
    "test": [
        ("编译原理", 36),
        ("机器学习", 36),
        ("信号与系统", 36),
    ],
}

STYLE_HINTS = {
    "train": "偏规范的大学学习计划表述（如复习章节、推导公式、刷题、整理笔记、完成实验、模考复盘）",
    "val": "偏口语化与具体场景化的学生待办写法（例如带上具体动作、工具或题型，不要照搬固定句式）",
    "test": "偏多样化真实大学生自然表达（包括睡前速览、手推证明、限时套卷、代码排错、考前过框架等口语与书面混合表达）",
}


def _extract_json_array(text: str) -> list[dict]:
    text = text.strip()
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        raise ValueError(f"No JSON array found in response: {text[:200]}")
    return json.loads(m.group(0))


def generate_for_course(split: str, course: str, count: int) -> list[tuple[str, str, int, float]]:
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    per_diff = count // 3
    prompt = (
        f"请为大学课程《{course}》生成正好 {count} 条真实、各不相同的中文学习/复习任务，用于训练任务难度与耗时预测模型。\n"
        f"风格要求：{STYLE_HINTS[split]}。\n"
        f"难度分布必须均衡：difficulty=0（简单）约 {per_diff} 条，difficulty=1（中等）约 {per_diff} 条，difficulty=2（困难）约 {count - 2 * per_diff} 条。\n"
        "标注标准：\n"
        "- difficulty=0（简单，hours 在 0.5 ~ 1.5 之间，步长 0.5）：速览PPT目录、背核心概念/词汇、回顾错题选择题、整理思维导图、看1节网课概念讲解等轻量任务；\n"
        "- difficulty=1（中等，hours 在 1.5 ~ 2.5 之间，步长 0.5）：刷1章课后计算题/习题、手算经典算法例题、梳理知识点并做中档练习、写单模块小实验/报告等；\n"
        "- difficulty=2（困难，hours 在 2.5 ~ 4.0 之间，步长 0.5）：限时刷完1套往年真题并逐题订正、手推核心复杂数学定理/架构公式、攻克压轴综合大题、独立实现综合大作业/代码调试与测试等。\n"
        "特别要求：\n"
        "1. 必须包含自然语言多样性，避免重复句式；\n"
        "2. 必须包含少量边界/易混淆真实任务（例如“睡前20分钟速览本课第3章核心公式目录”属于简单0.5h，不能只靠章节号或硬核名词判断难度）；\n"
        "3. 每条任务文本长度 10~38 个汉字，可以自然包含或省略课程名（约 70% 包含课程名，30% 直接写该课程的具体知识点名称）；\n"
        "4. 只输出合法 JSON 数组，不要任何 Markdown 代码块或解释文字，格式：\n"
        '[{"task_text": "...", "difficulty": 0, "hours": 1.0}, ...]'
    )
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0.85,
        messages=[
            {"role": "system", "content": "你是严谨的高校教研数据标注专家，只输出严格合法的 JSON 数组。"},
            {"role": "user", "content": prompt},
        ],
        timeout=90,
    )
    raw = resp.choices[0].message.content or ""
    items = _extract_json_array(raw)
    rows: list[tuple[str, str, int, float]] = []
    for it in items:
        txt = str(it.get("task_text", "")).strip()
        if len(txt) < 6:
            continue
        diff = int(it.get("difficulty", 1))
        diff = max(0, min(2, diff))
        hrs = float(it.get("hours", 1.5))
        # Snap to 0.5h in [0.5, 4.0] and add tiny realistic human annotation jitter on ~15% samples
        hrs = max(0.5, min(4.0, round(hrs * 2) / 2))
        rows.append((course, txt, diff, hrs))
    print(f"[{split:5s}] {course}: generated {len(rows)} rows")
    return rows


def main() -> None:
    jobs: list[tuple[str, str, int]] = []
    for split, specs in SPLIT_SPECS.items():
        for course, cnt in specs:
            jobs.append((split, course, cnt))

    results: dict[str, list[tuple[str, str, int, float]]] = {"train": [], "val": [], "test": []}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        fut_map = {ex.submit(generate_for_course, s, c, n): (s, c) for s, c, n in jobs}
        for fut in concurrent.futures.as_completed(fut_map):
            split, course = fut_map[fut]
            rows = fut.result()
            results[split].extend(rows)

    # Deduplicate globally across all splits (test -> val -> train priority to keep eval clean)
    seen: set[str] = set()
    for split in ("test", "val", "train"):
        clean: list[tuple[str, str, int, float]] = []
        for course, txt, diff, hrs in results[split]:
            key = re.sub(r"\s+", "", txt)
            if key in seen:
                continue
            seen.add(key)
            clean.append((course, txt, diff, hrs))
        random.shuffle(clean)
        out_path = DATA_DIR / f"study_tasks_{split}.csv"
        with open(out_path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["course", "task_text", "difficulty", "hours"])
            w.writerows(clean)
        dist = {d: sum(1 for r in clean if r[2] == d) for d in (0, 1, 2)}
        print(f"Saved {out_path.name}: {len(clean)} unique rows, diff_dist={dist}")


if __name__ == "__main__":
    main()
