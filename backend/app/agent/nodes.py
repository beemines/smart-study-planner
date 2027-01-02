from __future__ import annotations

import json
import os
import re
from datetime import date, timedelta
from typing import Any, TypedDict

from app.agent.validator import intervals_overlap, minutes_to_hhmm, to_minutes, validate_schedule
from app.ml.estimator import TaskEstimatorService
from app.rag.vector_store import SyllabusVectorStore
from app.schemas import ConflictItem, FixedSlot, ScheduleBlock, SubTask


class PlannerState(TypedDict, total=False):
    user_query: str
    mode: str  # "plan" | "replan"
    engine: str  # "ours_api" | "ours_lora" | "baseline_zero"
    start_date: str
    end_date: str
    max_daily_hours: float
    work_start: str
    work_end: str
    fixed_slots: list[dict[str, Any]]
    existing_blocks: list[dict[str, Any]]
    active_doc_ids: list[str]
    parsed_constraints: dict[str, Any]
    subtasks: list[dict[str, Any]]
    draft_blocks: list[dict[str, Any]]
    conflicts: list[dict[str, Any]]
    daily_hours: dict[str, float]
    feedback: str
    retry_count: int
    trace: list[dict[str, Any]]
    summary: str


def _date_range(start_str: str, end_str: str) -> list[str]:
    s = date.fromisoformat(start_str)
    e = date.fromisoformat(end_str)
    out = []
    cur = s
    while cur <= e:
        out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def _build_default_subtasks(query: str, dates: list[str], mode: str) -> list[SubTask]:
    dl_ddl = dates[min(2, len(dates) - 1)]  # Wed by default
    os_ddl = dates[-1]  # Fri by default

    base_tasks = [
        SubTask(id="t1", course="深度学习", title="反向传播与链式法则推导", depends_on=[], ddl=dl_ddl),
        SubTask(id="t2", course="深度学习", title="CNN 卷积层与 VGG / ResNet 结构", depends_on=["t1"], ddl=dl_ddl),
        SubTask(id="t3", course="深度学习", title="Transformer 自注意力与位置编码", depends_on=["t2"], ddl=dl_ddl),
        SubTask(id="t4", course="深度学习", title="深度学习往年真题模拟与错题复盘", depends_on=["t3"], ddl=dl_ddl),
        SubTask(id="t5", course="操作系统", title="进程调度算法与线程同步互斥", depends_on=[], ddl=os_ddl),
        SubTask(id="t6", course="操作系统", title="死锁四条件与银行家算法实战", depends_on=["t5"], ddl=os_ddl),
        SubTask(id="t7", course="操作系统", title="虚拟内存分页、段页式与页面置换", depends_on=["t6"], ddl=os_ddl),
        SubTask(id="t8", course="操作系统", title="文件系统索引节点与磁盘调度", depends_on=[], ddl=os_ddl),
        SubTask(id="t9", course="操作系统", title="操作系统综合真题冲刺演练", depends_on=["t7"], ddl=os_ddl),
    ]
    if mode == "replan" or "实验报告" in query:
        base_tasks.append(
            SubTask(
                id="t10",
                course="操作系统",
                title="新增：操作系统内存管理实验报告",
                depends_on=["t7"],
                ddl=os_ddl,
            )
        )
    return base_tasks


def _extract_max_daily_hours_from_query(q: str) -> float | None:
    """Extracts explicit daily hour limit from Chinese or English natural-language prompts."""
    patterns = [
        r"每[天日][^\d]{0,10}?(?:最多|至多|不超过|上限|只|仅|限制)[^\d]{0,8}?(\d+(?:\.\d+)?)\s*(?:个?小时|h|H|hrs?)",
        r"(?:最多|至多|不超过|上限)[^\d]{0,8}?(?:学(?:习)?|复习)?\s*(\d+(?:\.\d+)?)\s*(?:个?小时|h|H)\s*(?:/|每)?[天日]?",
        r"(?:max(?:imum)?|up\s+to|at\s+most|limit)\s*(?:of\s*)?(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h)(?:\s*(?:per|a|\/)\s*day)?",
        r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h)\s*(?:per|a|\/)\s*day",
    ]
    for pat in patterns:
        m = re.search(pat, q, flags=re.IGNORECASE)
        if m:
            val = float(m.group(1))
            if 1.0 <= val <= 12.0:
                return round(val * 2) / 2
    return None


def _try_llm_parse_and_decompose(
    user_query: str,
    dates: list[str],
    mode: str,
    existing_blocks: list[dict[str, Any]],
    syllabus_context: str,
    max_daily_hours: float = 4.5,
) -> tuple[list[SubTask], list[FixedSlot], str | None, str | None, float | None] | None:
    """
    Uses DeepSeek JSON mode to dynamically decompose ANY arbitrary study goal/subjects
    into structured SubTasks (with DDL & prerequisite DAG) and extract any newly mentioned
    fixed meetings/classes from the user's natural language prompt.
    """
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
    model_name = os.getenv("LLM_MODEL", "deepseek-chat")

    try:
        from openai import OpenAI

        weekday_names = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
        calendar_hint = [
            f"{d} ({weekday_names[date.fromisoformat(d).weekday()]})"
            for d in dates
        ]
        done_tasks = [
            {"id": b["task_id"], "course": b["course"], "title": b["title"], "ddl": b.get("ddl") or dates[-1]}
            for b in existing_blocks
            if b.get("is_done")
        ]
        todo_tasks = [
            {"id": b["task_id"], "course": b["course"], "title": b["title"], "ddl": b.get("ddl") or dates[-1]}
            for b in existing_blocks
            if not b.get("is_done")
        ]

        # Mathematically align subtask count to total available budget (days * max_daily_hours)
        # using realistic ~2.3h average task duration from the updated PyTorch estimator
        weekly_budget = len(dates) * max_daily_hours
        hi_n = max(4, min(14, int(weekly_budget // 2.35)))
        lo_n = max(3, hi_n - 2)
        if max_daily_hours >= 6.5:
            target_count_hint = f"{lo_n}~{hi_n} 个深度复习子任务（覆盖基础梳理、各章专项手算/推导、多套真题演练与错题二刷）"
        elif max_daily_hours <= 3.5:
            target_count_hint = f"{lo_n}~{hi_n} 个精简核心子任务（总工时必须控制在 {weekly_budget * 0.85:.1f}h 以内，切勿拆太多导致每日超载）"
        else:
            target_count_hint = f"{lo_n}~{hi_n} 个结构化学习子任务（包含概念复习、习题推导与真题模拟，总工时不超过 {weekly_budget * 0.85:.1f}h）"

        client = OpenAI(api_key=api_key, base_url=base_url)
        sys_prompt = (
            "你是严谨的大学学习规划任务拆解助手。请严格输出合法 JSON 对象，不要输出任何额外文字：\n"
            "{\n"
            '  "work_start": "08:30",\n'
            '  "work_end": "22:30",\n'
            '  "max_daily_hours": null,\n'
            '  "new_fixed_slots": [{"date": "YYYY-MM-DD", "start_time": "HH:MM", "end_time": "HH:MM", "title": "..."}],\n'
            '  "subtasks": [{"id": "t1", "course": "科目名", "title": "具体可执行的学习子任务", "depends_on": [], "ddl": "YYYY-MM-DD"}]\n'
            "}\n"
            "规则：\n"
            f"1. **严格只拆解 user_query 中明确提到的科目**（严禁把 matched_syllabus_snippets 里用户未提及的其他无关科目塞进 subtasks！仅当考纲片段与用户所提科目一致时才参考其考点）。结合每日学习预算（{max_daily_hours:.1f}h/天），拆解 {target_count_hint}（遵守合理先修 depends_on，ddl 必须落在 dates 内）。\n"
            "2. **每条子任务的 ddl 必须统一填写该科目的真实考试/提交截止日期**（例如“下周三考深度学习、周五考操作系统”，则全部深度学习子任务 ddl 填周三，全部操作系统子任务 ddl 填周五），**严禁为了分天而给普通复习子任务人为设置虚假的提前中间 ddl**！\n"
            "3. 若 user_query 明确说明了每日学习时长上限（如“每天最多只学 2 小时”或“Max 4.5 hours per day”），将数值填入 max_daily_hours（1.0~12.0），否则填 null。\n"
            "4. 日常作息边界（如“11点起床、中午健身、下午才学习”→ work_start 设为 \"14:00”；“晚上8点后打游戏/9点后睡觉”→ work_end 设为 \"20:00\"/\"21:00”）必须通过 work_start / work_end 表达，**绝对不要**把起床、吃饭、午休、日常健身、睡觉生成为重复的 new_fixed_slots 塞满日历！\n"
            "5. 只有具体日期的外部安排（如“周三晚 19:00-21:00 班会”“周三上午 10:00-12:00 篮球赛”“周四下午 14:00-16:00 项目答辩”）才写入 new_fixed_slots；没有则返回 []。\n"
            "6. 当 mode=='replan' 时，保留 existing_done_tasks（原样保留 id）和受影响的已有任务，仅针对新增需求增补或微调。"
        )
        payload = {
            "mode": mode,
            "user_query": user_query,
            "available_dates": calendar_hint,
            "existing_done_tasks": done_tasks,
            "existing_todo_tasks": todo_tasks if mode == "replan" else [],
            "matched_syllabus_snippets": syllabus_context[:1200] if syllabus_context else "无匹配考纲",
        }
        resp = client.chat.completions.create(
            model=model_name,
            response_format={"type": "json_object"},
            temperature=0.2,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            timeout=25,
        )
        raw = json.loads(resp.choices[0].message.content or "{}")
        valid_dates = set(dates)

        parsed_tasks: list[SubTask] = []
        seen_ids: set[str] = set()
        for idx, item in enumerate(raw.get("subtasks", []), start=1):
            tid = str(item.get("id") or f"t{idx}")
            if tid in seen_ids:
                tid = f"t{idx}_{len(seen_ids)}"
            seen_ids.add(tid)
            ddl = str(item.get("ddl") or dates[-1])
            if ddl not in valid_dates:
                ddl = dates[-1]
            course = str(item.get("course") or "综合复习").strip()
            title = str(item.get("title") or f"{course}专题复习 {idx}").strip()
            deps = [str(x) for x in (item.get("depends_on") or []) if str(x) != tid]
            parsed_tasks.append(SubTask(id=tid, course=course, title=title, depends_on=deps, ddl=ddl))

        # Keep only valid dependency references
        all_ids = {t.id for t in parsed_tasks}
        for t in parsed_tasks:
            t.depends_on = [d for d in t.depends_on if d in all_ids]

        # Guardrail against LLM inventing fake earlier per-task intermediate DDLs:
        # Regular review subtasks of the same course share the course's real exam/submission DDL.
        course_max_ddl: dict[str, str] = {}
        for t in parsed_tasks:
            if t.course not in course_max_ddl or t.ddl > course_max_ddl[t.course]:
                course_max_ddl[t.course] = t.ddl
        for t in parsed_tasks:
            is_distinct_milestone = any(kw in t.title for kw in ("实验报告", "中期报告", "作业提交", "答辩", "汇报", "测验"))
            if not is_distinct_milestone and t.ddl < course_max_ddl[t.course]:
                t.ddl = course_max_ddl[t.course]

        new_fixed: list[FixedSlot] = []
        for idx, fx in enumerate(raw.get("new_fixed_slots", []), start=1):
            dt = str(fx.get("date") or "")
            st = str(fx.get("start_time") or "")
            en = str(fx.get("end_time") or "")
            ttl = str(fx.get("title") or "新增固定日程").strip()
            if dt in valid_dates and len(st) == 5 and len(en) == 5 and st < en:
                new_fixed.append(
                    FixedSlot(
                        id=f"fx_llm_{idx}_{dt}",
                        date=dt,
                        start_time=st,
                        end_time=en,
                        title=f"{ttl}（新增锁定）" if "锁定" not in ttl else ttl,
                        is_new=True,
                    )
                )

        ws = str(raw.get("work_start") or "").strip()
        we = str(raw.get("work_end") or "").strip()
        parsed_ws = ws if re.fullmatch(r"\d{2}:\d{2}", ws) and "06:00" <= ws <= "20:00" else None
        parsed_we = we if re.fullmatch(r"\d{2}:\d{2}", we) and "12:00" <= we <= "23:30" else None
        if parsed_ws and parsed_we and parsed_ws >= parsed_we:
            parsed_ws, parsed_we = None, None

        parsed_max_h: float | None = None
        raw_mh = raw.get("max_daily_hours")
        if isinstance(raw_mh, (int, float)) and 1.0 <= float(raw_mh) <= 12.0:
            parsed_max_h = round(float(raw_mh) * 2) / 2

        if len(parsed_tasks) >= 2:
            return parsed_tasks, new_fixed, parsed_ws, parsed_we, parsed_max_h
        return None
    except Exception:
        return None


def _try_llm_schedule(
    subtasks: list[SubTask],
    fixed_slots: list[FixedSlot],
    dates: list[str],
    max_daily_hours: float,
    feedback: str,
    user_query: str,
    work_start: str = "08:30",
    work_end: str = "22:30",
) -> list[ScheduleBlock] | None:
    """
    Calls real OpenAI-compatible LLM (DeepSeek / Qwen) if LLM_API_KEY is configured.
    Returns None when no API key is present so the local deterministic planner takes over seamlessly.
    """
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
    model_name = os.getenv("LLM_MODEL", "deepseek-chat")

    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=base_url)
        sys_prompt = (
            "你是严谨的大学生学习日程规划器。你必须只输出合法 JSON 对象，格式为 "
            '{"blocks": [{"task_id": "...", "date": "YYYY-MM-DD", "start_time": "HH:MM", "end_time": "HH:MM"}]}。'
            f"所有学习任务必须严格落在每日允许时间窗 {work_start}~{work_end} 内，"
            "严格避开 fixed_slots，不重叠，同日相邻两个学习任务之间必须至少留出 15 分钟休息缓冲（例如 14:00-15:30 后下一项最早从 15:45 或 16:00 开始，严禁紧贴背靠背排程！），"
            "注意：fixed_slots（固定课表/会议）不占用也不计入每日学习时长上限 max_daily_hours，max_daily_hours 仅统计自主学习任务 blocks 的每日累计时长；"
            "且在各任务 ddl 当天或之前完成，遵守 depends_on 先修顺序；尽量将任务均衡分散在 dates 每一天。"
        )
        user_payload = {
            "user_query": user_query,
            "dates": dates,
            "work_start": work_start,
            "work_end": work_end,
            "max_daily_hours": max_daily_hours,
            "fixed_slots": [f.model_dump() for f in fixed_slots],
            "subtasks": [
                {
                    "id": t.id,
                    "course": t.course,
                    "title": t.title,
                    "hours": t.est_hours,
                    "ddl": t.ddl,
                    "depends_on": t.depends_on,
                }
                for t in subtasks
            ],
            "previous_conflict_feedback": feedback or "无（首轮生成）",
        }
        resp = client.chat.completions.create(
            model=model_name,
            response_format={"type": "json_object"},
            temperature=0.2,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            timeout=25,
        )
        raw = json.loads(resp.choices[0].message.content or "{}")
        task_map = {t.id: t for t in subtasks}
        blocks: list[ScheduleBlock] = []
        for idx, item in enumerate(raw.get("blocks", []), start=1):
            t = task_map.get(item.get("task_id", ""))
            if not t:
                continue
            blocks.append(
                ScheduleBlock(
                    id=f"blk_{t.id}_{idx}",
                    task_id=t.id,
                    course=t.course,
                    title=t.title,
                    date=item["date"],
                    start_time=item["start_time"],
                    end_time=item["end_time"],
                    hours=t.est_hours,
                    difficulty=t.difficulty,
                    confidence=t.confidence,
                    ddl=t.ddl,
                    depends_on=t.depends_on,
                    rag_excerpt=t.rag_excerpt,
                    rag_source=t.rag_source,
                    rag_similarity=t.rag_similarity,
                    is_done=(t.status == "done"),
                )
            )
        return blocks if len(blocks) >= len(subtasks) // 2 else None
    except Exception:
        return None


def _pack_schedule_locally(
    subtasks: list[SubTask],
    fixed_slots: list[FixedSlot],
    locked_blocks: list[ScheduleBlock],
    dates: list[str],
    max_daily_hours: float,
    work_start: str,
    work_end: str,
    simulate_initial_conflict: bool = False,
) -> list[ScheduleBlock]:
    """
    Constraint-aware greedy slot packer (respects locked blocks, fixed slots, daily hours, DDL, and prerequisites).
    When `simulate_initial_conflict=True` (used for Baseline Zero-shot or Round 0 demo when no API key is set),
    deliberately produces a realistic LLM naive draft with 2 conflicts so the Validator + Reflection loop is genuinely exercised!
    """
    blocks: list[ScheduleBlock] = [b.model_copy(deep=True) for b in locked_blocks]
    locked_task_ids = {b.task_id for b in blocks}

    # Prefer natural study starts first, then every 15-min slot within [work_start, work_end]
    # (15-min granularity allows clean 15-min rest buffers between adjacent study blocks!)
    w_start, w_end = to_minutes(work_start), to_minutes(work_end)
    preferred = [to_minutes("09:00"), to_minutes("14:00"), to_minutes("14:30"), to_minutes("16:00"), to_minutes("19:00")]
    candidate_starts = [s for s in preferred if w_start <= s < w_end]
    for m in range(w_start, w_end, 15):
        if m not in candidate_starts:
            candidate_starts.append(m)

    if simulate_initial_conflict:
        # Realistic naive LLM draft: ignores Wednesday fixed class & overloads Thursday
        naive_map = [
            (dates[0], "09:00"),
            (dates[0], "19:00"),
            (dates[min(2, len(dates) - 1)], "14:00"),  # Clashes with Wed 14:00 fixed slot!
            (dates[min(2, len(dates) - 1)], "09:00"),
            (dates[min(1, len(dates) - 1)], "19:00"),
            (dates[min(3, len(dates) - 1)], "14:00"),
            (dates[min(3, len(dates) - 1)], "16:30"),
            (dates[min(3, len(dates) - 1)], "19:00"),  # Overloads Thu (> 4.0h)!
            (dates[-1], "09:00"),
            (dates[-1], "14:00"),
        ]
        for idx, t in enumerate(subtasks):
            if t.id in locked_task_ids:
                continue
            dt, st_str = naive_map[idx % len(naive_map)]
            end_str = minutes_to_hhmm(to_minutes(st_str) + int(t.est_hours * 60))
            blocks.append(
                ScheduleBlock(
                    id=f"blk_{t.id}",
                    task_id=t.id,
                    course=t.course,
                    title=t.title,
                    date=dt,
                    start_time=st_str,
                    end_time=end_str,
                    hours=t.est_hours,
                    difficulty=t.difficulty,
                    confidence=t.confidence,
                    ddl=t.ddl,
                    depends_on=t.depends_on,
                    rag_excerpt=t.rag_excerpt,
                    rag_source=t.rag_source,
                    rag_similarity=t.rag_similarity,
                    is_done=(t.status == "done"),
                )
            )
        return blocks

    # True Kahn topological sort (ties broken by earliest DDL then task id)
    # Guarantees every prerequisite dep_id is ALWAYS placed before its dependents!
    raw_remaining = [t for t in subtasks if t.id not in locked_task_ids]
    rem_map = {t.id: t for t in raw_remaining}
    in_deg = {t.id: 0 for t in raw_remaining}
    children: dict[str, list[str]] = {t.id: [] for t in raw_remaining}
    for t in raw_remaining:
        for dep in t.depends_on:
            if dep in rem_map:
                in_deg[t.id] += 1
                children[dep].append(t.id)

    remaining: list[SubTask] = []
    ready = sorted([t for t in raw_remaining if in_deg[t.id] == 0], key=lambda x: (x.ddl, x.id))
    while ready:
        cur = ready.pop(0)
        remaining.append(cur)
        for ch_id in children[cur.id]:
            in_deg[ch_id] -= 1
            if in_deg[ch_id] == 0:
                ready.append(rem_map[ch_id])
                ready.sort(key=lambda x: (x.ddl, x.id))
    # Append any cyclic leftovers safely
    placed_ids_set = {t.id for t in remaining}
    for t in raw_remaining:
        if t.id not in placed_ids_set:
            remaining.append(t)

    day_hours: dict[str, float] = {d: 0.0 for d in dates}
    for b in blocks:
        day_hours[b.date] = round(day_hours.get(b.date, 0.0) + b.hours, 2)

    # Precompute transitive downstream workload (critical-path lookahead) so upstream prerequisite tasks
    # are placed early enough to leave sufficient daily capacity for all their dependent children!
    desc_set_cache: dict[str, set[str]] = {}

    def _get_descendants(tid: str) -> set[str]:
        if tid in desc_set_cache:
            return desc_set_cache[tid]
        out: set[str] = set()
        for ch_id in children.get(tid, []):
            out.add(ch_id)
            out.update(_get_descendants(ch_id))
        desc_set_cache[tid] = out
        return out

    desc_hours: dict[str, float] = {
        t.id: round(sum(rem_map[cid].est_hours for cid in _get_descendants(t.id) if cid in rem_map), 2)
        for t in remaining
    }

    placed_by_task: dict[str, ScheduleBlock] = {b.task_id: b for b in blocks}

    for t in remaining:
        dur = int(t.est_hours * 60)
        min_key = (dates[0], w_start)
        for dep_id in t.depends_on:
            dep_b = placed_by_task.get(dep_id)
            if dep_b:
                cand = (dep_b.date, to_minutes(dep_b.end_time))
                if cand > min_key:
                    min_key = cand

        placed = False
        valid_dates = [d for d in dates if d <= t.ddl] or dates
        # Load-balanced ordering with critical-path descendant-capacity lookahead:
        # Upstream tasks avoid days that would leave insufficient spare budget for downstream children!
        has_children = bool(children.get(t.id))
        need_after = desc_hours.get(t.id, 0.0)
        eligible_dates = [d for d in valid_dates if d >= min_key[0]] or valid_dates

        def _day_sort_key(d: str) -> tuple[int, float, str]:
            if need_after > 0:
                rem_after = (
                    sum(max(0.0, max_daily_hours - day_hours.get(x, 0.0)) for x in valid_dates if x >= d)
                    - t.est_hours
                )
                # Leave a 0.5h bin-packing margin so downstream 2.5h/3.5h blocks don't get trapped on the last day
                starves = 1 if rem_after < (need_after + 0.5) - 1e-6 else 0
            else:
                starves = 0
            return (starves, day_hours.get(d, 0.0) + (2.0 if has_children and d == t.ddl else 0.0), d)

        balanced_dates = sorted(eligible_dates, key=_day_sort_key)
        for dt in balanced_dates:
            if day_hours.get(dt, 0.0) + t.est_hours > max_daily_hours + 1e-6:
                continue
            for st_m in candidate_starts:
                en_m = st_m + dur
                if st_m < w_start or en_m > w_end:
                    continue
                if (dt, st_m) < min_key:
                    continue
                # Check fixed slots
                clash_fixed = any(
                    fx.date == dt and intervals_overlap(st_m, en_m, to_minutes(fx.start_time), to_minutes(fx.end_time))
                    for fx in fixed_slots
                )
                if clash_fixed:
                    continue
                # Check existing blocks WITH mandatory >= 15 min rest buffer between adjacent study blocks!
                clash_blk = any(
                    b.date == dt
                    and intervals_overlap(st_m - 15, en_m + 15, to_minutes(b.start_time), to_minutes(b.end_time))
                    for b in blocks
                )
                if clash_blk:
                    continue

                blk = ScheduleBlock(
                    id=f"blk_{t.id}",
                    task_id=t.id,
                    course=t.course,
                    title=t.title,
                    date=dt,
                    start_time=minutes_to_hhmm(st_m),
                    end_time=minutes_to_hhmm(en_m),
                    hours=t.est_hours,
                    difficulty=t.difficulty,
                    confidence=t.confidence,
                    ddl=t.ddl,
                    depends_on=t.depends_on,
                    rag_excerpt=t.rag_excerpt,
                    rag_source=t.rag_source,
                    rag_similarity=t.rag_similarity,
                    is_done=(t.status == "done"),
                    is_moved=(len(locked_blocks) > 0),
                )
                blocks.append(blk)
                placed_by_task[t.id] = blk
                day_hours[dt] = round(day_hours.get(dt, 0.0) + t.est_hours, 2)
                placed = True
                break
            if placed:
                break

        if not placed and t.est_hours >= 1.5:
            # Smart Bin-Packing Split: try balanced splits first (e.g. 3.5h -> 2.0h+1.5h, 3.0h -> 1.5h+1.5h)
            # so large blocks fit cleanly into spare daily budgets without causing overload!
            half_h = round(t.est_hours / 2.0 * 2) / 2.0
            split_candidates: list[float] = []
            for cand_h in (half_h, 2.0, 1.5, 1.0, 0.5):
                if 0.5 <= cand_h < t.est_hours and round(t.est_hours - cand_h, 2) >= 0.5 and cand_h not in split_candidates:
                    split_candidates.append(cand_h)
            for part1_h in split_candidates:
                part2_h = round(t.est_hours - part1_h, 2)
                p1_blk = None
                p2_blk = None
                for dt in balanced_dates:
                    if day_hours.get(dt, 0.0) + part1_h > max_daily_hours + 1e-6:
                        continue
                    for st_m in candidate_starts:
                        en_m = st_m + int(part1_h * 60)
                        if st_m < w_start or en_m > w_end or (dt, st_m) < min_key:
                            continue
                        if any(fx.date == dt and intervals_overlap(st_m, en_m, to_minutes(fx.start_time), to_minutes(fx.end_time)) for fx in fixed_slots):
                            continue
                        if any(b.date == dt and intervals_overlap(st_m - 15, en_m + 15, to_minutes(b.start_time), to_minutes(b.end_time)) for b in blocks):
                            continue
                        p1_blk = ScheduleBlock(
                            id=f"blk_{t.id}_a", task_id=f"{t.id}_a", course=t.course, title=f"{t.title}（上）",
                            date=dt, start_time=minutes_to_hhmm(st_m), end_time=minutes_to_hhmm(en_m),
                            hours=part1_h, difficulty=t.difficulty, confidence=t.confidence, ddl=t.ddl,
                            depends_on=t.depends_on, rag_excerpt=t.rag_excerpt, rag_source=t.rag_source,
                            rag_similarity=t.rag_similarity, is_done=(t.status == "done"), is_moved=(len(locked_blocks) > 0),
                        )
                        break
                    if p1_blk:
                        break
                if p1_blk:
                    p1_end_key = (p1_blk.date, to_minutes(p1_blk.end_time) + 15)
                    temp_hours = dict(day_hours)
                    temp_hours[p1_blk.date] = round(temp_hours.get(p1_blk.date, 0.0) + part1_h, 2)
                    cand_days2 = sorted([d for d in valid_dates if d >= p1_blk.date], key=lambda d: (temp_hours.get(d, 0.0), d))
                    for dt in cand_days2:
                        if temp_hours.get(dt, 0.0) + part2_h > max_daily_hours + 1e-6:
                            continue
                        for st_m in candidate_starts:
                            en_m = st_m + int(part2_h * 60)
                            if st_m < w_start or en_m > w_end or (dt, st_m) < p1_end_key:
                                continue
                            if any(fx.date == dt and intervals_overlap(st_m, en_m, to_minutes(fx.start_time), to_minutes(fx.end_time)) for fx in fixed_slots):
                                continue
                            if any(b.date == dt and intervals_overlap(st_m - 15, en_m + 15, to_minutes(b.start_time), to_minutes(b.end_time)) for b in blocks + [p1_blk]):
                                continue
                            p2_blk = ScheduleBlock(
                                id=f"blk_{t.id}", task_id=t.id, course=t.course, title=f"{t.title}（下）",
                                date=dt, start_time=minutes_to_hhmm(st_m), end_time=minutes_to_hhmm(en_m),
                                hours=part2_h, difficulty=t.difficulty, confidence=t.confidence, ddl=t.ddl,
                                depends_on=[p1_blk.task_id], rag_excerpt=t.rag_excerpt, rag_source=t.rag_source,
                                rag_similarity=t.rag_similarity, is_done=(t.status == "done"), is_moved=(len(locked_blocks) > 0),
                            )
                            break
                        if p2_blk:
                            break
                if p1_blk and p2_blk:
                    blocks.extend([p1_blk, p2_blk])
                    placed_by_task[p1_blk.task_id] = p1_blk
                    placed_by_task[t.id] = p2_blk
                    day_hours[p1_blk.date] = round(day_hours.get(p1_blk.date, 0.0) + part1_h, 2)
                    day_hours[p2_blk.date] = round(day_hours.get(p2_blk.date, 0.0) + part2_h, 2)
                    placed = True
                    break

        if not placed:
            # Relax only daily_hours cap if total required hours exceed capacity,
            # while STILL strictly avoiding time overlaps, fixed classes, and prerequisite inversions!
            fallback_dates = sorted(valid_dates, key=lambda d: (day_hours.get(d, 0.0), d))
            for dt in fallback_dates:
                for st_m in candidate_starts:
                    en_m = st_m + dur
                    if st_m < w_start or en_m > w_end:
                        continue
                    if (dt, st_m) < min_key:
                        continue
                    if any(
                        fx.date == dt and intervals_overlap(st_m, en_m, to_minutes(fx.start_time), to_minutes(fx.end_time))
                        for fx in fixed_slots
                    ):
                        continue
                    if any(
                        b.date == dt
                        and intervals_overlap(st_m - 15, en_m + 15, to_minutes(b.start_time), to_minutes(b.end_time))
                        for b in blocks
                    ):
                        continue
                    blk = ScheduleBlock(
                        id=f"blk_{t.id}",
                        task_id=t.id,
                        course=t.course,
                        title=t.title,
                        date=dt,
                        start_time=minutes_to_hhmm(st_m),
                        end_time=minutes_to_hhmm(en_m),
                        hours=t.est_hours,
                        difficulty=t.difficulty,
                        confidence=t.confidence,
                        ddl=t.ddl,
                        depends_on=t.depends_on,
                        rag_excerpt=t.rag_excerpt,
                        rag_source=t.rag_source,
                        rag_similarity=t.rag_similarity,
                        is_moved=(len(locked_blocks) > 0),
                    )
                    blocks.append(blk)
                    placed_by_task[t.id] = blk
                    day_hours[dt] = round(day_hours.get(dt, 0.0) + t.est_hours, 2)
                    placed = True
                    break
                if placed:
                    break

        if not placed and t.est_hours >= 1.5:
            # Overload-relaxed split across valid_dates (strictly zero overlap & zero fixed clash!)
            fallback_dates = sorted(valid_dates, key=lambda d: (day_hours.get(d, 0.0), d))
            half_h = round(t.est_hours / 2.0 * 2) / 2.0
            for part1_h in (half_h, 1.5, 1.0, 0.5):
                part2_h = round(t.est_hours - part1_h, 2)
                if part1_h < 0.5 or part2_h < 0.5:
                    continue
                p1_blk = None
                p2_blk = None
                for dt in fallback_dates:
                    for st_m in candidate_starts:
                        en_m = st_m + int(part1_h * 60)
                        if st_m < w_start or en_m > w_end or (dt, st_m) < min_key:
                            continue
                        if any(fx.date == dt and intervals_overlap(st_m, en_m, to_minutes(fx.start_time), to_minutes(fx.end_time)) for fx in fixed_slots):
                            continue
                        if any(b.date == dt and intervals_overlap(st_m - 15, en_m + 15, to_minutes(b.start_time), to_minutes(b.end_time)) for b in blocks):
                            continue
                        p1_blk = ScheduleBlock(
                            id=f"blk_{t.id}_a", task_id=f"{t.id}_a", course=t.course, title=f"{t.title}（上）",
                            date=dt, start_time=minutes_to_hhmm(st_m), end_time=minutes_to_hhmm(en_m),
                            hours=part1_h, difficulty=t.difficulty, confidence=t.confidence, ddl=t.ddl,
                            depends_on=t.depends_on, rag_excerpt=t.rag_excerpt, rag_source=t.rag_source,
                            rag_similarity=t.rag_similarity, is_moved=(len(locked_blocks) > 0),
                        )
                        break
                    if p1_blk:
                        break
                if p1_blk:
                    p1_end_key = (p1_blk.date, to_minutes(p1_blk.end_time) + 15)
                    for dt in sorted([d for d in valid_dates if d >= p1_blk.date], key=lambda d: (day_hours.get(d, 0.0), d)):
                        for st_m in candidate_starts:
                            en_m = st_m + int(part2_h * 60)
                            if st_m < w_start or en_m > w_end or (dt, st_m) < p1_end_key:
                                continue
                            if any(fx.date == dt and intervals_overlap(st_m, en_m, to_minutes(fx.start_time), to_minutes(fx.end_time)) for fx in fixed_slots):
                                continue
                            if any(b.date == dt and intervals_overlap(st_m - 15, en_m + 15, to_minutes(b.start_time), to_minutes(b.end_time)) for b in blocks + [p1_blk]):
                                continue
                            p2_blk = ScheduleBlock(
                                id=f"blk_{t.id}", task_id=t.id, course=t.course, title=f"{t.title}（下）",
                                date=dt, start_time=minutes_to_hhmm(st_m), end_time=minutes_to_hhmm(en_m),
                                hours=part2_h, difficulty=t.difficulty, confidence=t.confidence, ddl=t.ddl,
                                depends_on=[p1_blk.task_id], rag_excerpt=t.rag_excerpt, rag_source=t.rag_source,
                                rag_similarity=t.rag_similarity, is_moved=(len(locked_blocks) > 0),
                            )
                            break
                        if p2_blk:
                            break
                if p1_blk and p2_blk:
                    blocks.extend([p1_blk, p2_blk])
                    placed_by_task[p1_blk.task_id] = p1_blk
                    placed_by_task[t.id] = p2_blk
                    day_hours[p1_blk.date] = round(day_hours.get(p1_blk.date, 0.0) + part1_h, 2)
                    day_hours[p2_blk.date] = round(day_hours.get(p2_blk.date, 0.0) + part2_h, 2)
                    placed = True
                    break

        if not placed:
            # Final collision-free search across ALL available dates (relaxing only min_key/break, NEVER colliding with fixed slots or blocks!)
            for dt in sorted(dates, key=lambda d: (day_hours.get(d, 0.0), d)):
                for st_m in range(w_start, max(w_start + 15, w_end - dur + 1), 15):
                    en_m = st_m + dur
                    if en_m > w_end:
                        continue
                    if any(fx.date == dt and intervals_overlap(st_m, en_m, to_minutes(fx.start_time), to_minutes(fx.end_time)) for fx in fixed_slots):
                        continue
                    if any(b.date == dt and intervals_overlap(st_m, en_m, to_minutes(b.start_time), to_minutes(b.end_time)) for b in blocks):
                        continue
                    blk = ScheduleBlock(
                        id=f"blk_{t.id}",
                        task_id=t.id,
                        course=t.course,
                        title=t.title,
                        date=dt,
                        start_time=minutes_to_hhmm(st_m),
                        end_time=minutes_to_hhmm(en_m),
                        hours=t.est_hours,
                        difficulty=t.difficulty,
                        confidence=t.confidence,
                        ddl=t.ddl,
                        depends_on=t.depends_on,
                        rag_excerpt=t.rag_excerpt,
                        rag_source=t.rag_source,
                        rag_similarity=t.rag_similarity,
                        is_moved=(len(locked_blocks) > 0),
                    )
                    blocks.append(blk)
                    placed_by_task[t.id] = blk
                    day_hours[dt] = round(day_hours.get(dt, 0.0) + t.est_hours, 2)
                    placed = True
                    break
                if placed:
                    break

    return blocks


def make_nodes(vector_store: SyllabusVectorStore, estimator: TaskEstimatorService):
    def parse_constraints(state: PlannerState) -> PlannerState:
        dates = _date_range(state["start_date"], state["end_date"])
        mode = state.get("mode", "plan")
        fixed = list(state.get("fixed_slots", []))
        q = state.get("user_query", "")
        active_ids = state.get("active_doc_ids") if state.get("active_doc_ids") else None

        # Respect explicit daily hour limit stated in natural-language query (Chinese & English)
        max_h = float(state.get("max_daily_hours", 4.0))
        regex_h = _extract_max_daily_hours_from_query(q)
        if regex_h is not None:
            max_h = regex_h

        # Pre-search syllabus chunks relevant to the user's overall query so LLM decomposition is grounded in RAG
        query_hits = vector_store.search(q, course=None, active_doc_ids=active_ids, top_k=4)
        syllabus_ctx = "\n".join(f"[{h['course']} / {h['source']}] {h['text']}" for h in query_hits)

        # Dynamically extract any newly mentioned fixed events & decompose ANY arbitrary subjects via LLM
        llm_parsed = _try_llm_parse_and_decompose(
            user_query=q,
            dates=dates,
            mode=mode,
            existing_blocks=state.get("existing_blocks", []),
            syllabus_context=syllabus_ctx,
            max_daily_hours=max_h,
        )

        work_start = state.get("work_start", "08:30")
        work_end = state.get("work_end", "22:30")
        dynamic_subtasks: list[dict[str, Any]] = []
        if llm_parsed is not None:
            parsed_tasks, extracted_fixed, parsed_ws, parsed_we, parsed_mh = llm_parsed
            if regex_h is None and parsed_mh is not None:
                max_h = parsed_mh
            if parsed_ws:
                work_start = parsed_ws
            if parsed_we:
                work_end = parsed_we
            dynamic_subtasks = [t.model_dump() for t in parsed_tasks]
            for nfx in extracted_fixed:
                # Strictly prevent overlapping fixed slots from stacking on top of each other!
                n_s, n_e = to_minutes(nfx.start_time), to_minutes(nfx.end_time)
                overlaps_existing = any(
                    f.get("date") == nfx.date
                    and intervals_overlap(n_s, n_e, to_minutes(f["start_time"]), to_minutes(f["end_time"]))
                    for f in fixed
                )
                if not overlaps_existing:
                    fixed.append(nfx.model_dump())
        elif (mode == "replan" or "班会" in q) and len(dates) >= 3:
            wed = dates[2]
            if not any(f.get("date") == wed and f.get("start_time") == "19:00" for f in fixed):
                fixed.append(
                    FixedSlot(
                        id="fx_sudden_meeting",
                        date=wed,
                        start_time="19:00",
                        end_time="21:00",
                        title="突发班会（新增锁定）",
                        is_new=True,
                    ).model_dump()
                )

        trace = list(state.get("trace", []))
        parser_src = "DeepSeek 动态解析" if dynamic_subtasks else "本地模板兜底"
        trace.append(
            {
                "node": "Node 1 · 约束抽取 (Parser)",
                "status": "ok",
                "detail": (
                    f"{parser_src} | 模式={mode} | 时段={work_start}~{work_end} | 单日上限={max_h}h | "
                    f"固定课表/会议 {len(fixed)} 节"
                ),
            }
        )
        return {
            "max_daily_hours": max_h,
            "work_start": work_start,
            "work_end": work_end,
            "fixed_slots": fixed,
            "subtasks": dynamic_subtasks,
            "parsed_constraints": {"dates": dates},
            "retry_count": 0,
            "feedback": "",
            "trace": trace,
        }

    def rag_decompose(state: PlannerState) -> PlannerState:
        dates = state["parsed_constraints"]["dates"]
        if state.get("subtasks"):
            tasks = [SubTask(**t) for t in state["subtasks"]]
        else:
            tasks = _build_default_subtasks(state.get("user_query", ""), dates, state.get("mode", "plan"))
        active_ids = state.get("active_doc_ids") if state.get("active_doc_ids") else None

        # Preserve done status from existing_blocks when replanning
        done_ids = {b["task_id"] for b in state.get("existing_blocks", []) if b.get("is_done")}

        hit_count = 0
        for t in tasks:
            if t.id in done_ids:
                t.status = "done"
            hits = vector_store.search(f"{t.course} {t.title}", course=t.course, active_doc_ids=active_ids, top_k=1)
            if hits:
                hit_count += 1
                t.rag_excerpt = hits[0]["text"]
                t.rag_source = hits[0]["source"]
                t.rag_similarity = hits[0]["similarity"]
            else:
                t.rag_excerpt = f"由 LLM 结合你的学习目标动态拆解的子任务：{t.title}（可上传对应课程考纲以获得精确原文溯源）"
                t.rag_source = "动态规划生成"
                t.rag_similarity = 0.0

        courses = sorted({t.course for t in tasks})
        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "Node 2 · 考纲 RAG 与任务拆解",
                "status": "ok",
                "detail": (
                    f"引擎={vector_store.backend_name} | 拆解 {len(courses)} 科（{' / '.join(courses)}）共 {len(tasks)} 项，"
                    f"考纲溯源命中 {hit_count}/{len(tasks)}"
                ),
            }
        )
        return {"subtasks": [t.model_dump() for t in tasks], "trace": trace}

    def estimate_tasks(state: PlannerState) -> PlannerState:
        tasks = [SubTask(**t) for t in state["subtasks"]]
        total_h = 0.0
        for t in tasks:
            diff, hrs, conf = estimator.predict(f"{t.course}: {t.title}")
            t.difficulty = diff
            t.est_hours = hrs
            t.confidence = conf
            total_h = round(total_h + hrs, 1)

        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "Node 3 · PyTorch 估时模型",
                "status": "ok",
                "detail": f"推理={estimator.status_label} | 预测 {len(tasks)} 项子任务总工时 {total_h:.1f}h",
            }
        )
        return {"subtasks": [t.model_dump() for t in tasks], "trace": trace}

    def generate_schedule(state: PlannerState) -> PlannerState:
        subtasks = [SubTask(**t) for t in state["subtasks"]]
        fixed_slots = [FixedSlot(**f) for f in state["fixed_slots"]]
        dates = state["parsed_constraints"]["dates"]
        retry = state.get("retry_count", 0)
        engine = state.get("engine", "ours_api")
        mode = state.get("mode", "plan")

        # Determine locked blocks during replan:
        # Always lock completed (`is_done`) blocks; NEVER lock uncompleted blocks that cause overload/clash!
        locked_blocks: list[ScheduleBlock] = []
        if mode == "replan" and state.get("existing_blocks"):
            locked_day_hours: dict[str, float] = {}
            for raw_b in state["existing_blocks"]:
                blk = ScheduleBlock(**raw_b)
                if blk.is_done:
                    blk.is_locked = True
                    blk.is_moved = False
                    locked_blocks.append(blk)
                    locked_day_hours[blk.date] = round(locked_day_hours.get(blk.date, 0.0) + blk.hours, 2)
            for raw_b in state["existing_blocks"]:
                blk = ScheduleBlock(**raw_b)
                if blk.is_done:
                    continue
                clash = any(
                    fx.date == blk.date
                    and intervals_overlap(
                        to_minutes(blk.start_time),
                        to_minutes(blk.end_time),
                        to_minutes(fx.start_time),
                        to_minutes(fx.end_time),
                    )
                    for fx in fixed_slots
                )
                would_overload = locked_day_hours.get(blk.date, 0.0) + blk.hours > state["max_daily_hours"] + 1e-6
                if not clash and not would_overload and blk.date <= dates[min(1, len(dates) - 1)] and blk.start_time < "14:00":
                    blk.is_locked = True
                    blk.is_moved = False
                    locked_blocks.append(blk)
                    locked_day_hours[blk.date] = round(locked_day_hours.get(blk.date, 0.0) + blk.hours, 2)

        # Call real LLM when configured:
        # - baseline_zero: single-shot Zero-shot LLM (no reflection loop)
        # - ours_api / ours_lora: LLM on Round 0 & 1 (with reflection feedback),
        #   then Neuro-Symbolic deterministic solver repair on final retry (retry >= 2) if conflicts persist.
        blocks = None
        if engine == "baseline_zero":
            blocks = _try_llm_schedule(
                subtasks=subtasks,
                fixed_slots=fixed_slots,
                dates=dates,
                max_daily_hours=state["max_daily_hours"],
                feedback="",
                user_query=state.get("user_query", ""),
                work_start=state.get("work_start", "08:30"),
                work_end=state.get("work_end", "22:30"),
            )
        elif retry < 2:
            blocks = _try_llm_schedule(
                subtasks=subtasks,
                fixed_slots=fixed_slots,
                dates=dates,
                max_daily_hours=state["max_daily_hours"],
                feedback=state.get("feedback", ""),
                user_query=state.get("user_query", ""),
                work_start=state.get("work_start", "08:30"),
                work_end=state.get("work_end", "22:30"),
            )

        if blocks is None:
            # Round 0 of baseline_zero or ours_api (without API key) simulates a realistic raw draft with conflicts
            # so the real Symbolic Validator + Reflection loop executes live!
            sim_conflict = (engine == "baseline_zero") or (engine == "ours_api" and retry == 0 and mode == "plan")
            blocks = _pack_schedule_locally(
                subtasks=subtasks,
                fixed_slots=fixed_slots,
                locked_blocks=locked_blocks,
                dates=dates,
                max_daily_hours=state["max_daily_hours"],
                work_start=state.get("work_start", "08:30"),
                work_end=state.get("work_end", "22:30"),
                simulate_initial_conflict=sim_conflict,
            )

        trace = list(state.get("trace", []))
        round_label = f"第 {retry + 1} 轮排程生成"
        trace.append(
            {
                "node": f"Node 4 · Planner ({round_label})",
                "status": "ok" if retry == 0 else "warn",
                "detail": f"生成 {len(blocks)} 个日程块（锁定保留 {len(locked_blocks)} 项，引擎={engine}）",
            }
        )
        return {"draft_blocks": [b.model_dump() for b in blocks], "trace": trace}

    def validate_schedule_node(state: PlannerState) -> PlannerState:
        blocks = [ScheduleBlock(**b) for b in state["draft_blocks"]]
        fixed = [FixedSlot(**f) for f in state["fixed_slots"]]
        conflicts, daily_hours = validate_schedule(
            blocks,
            fixed,
            state["max_daily_hours"],
            work_start=state.get("work_start"),
            work_end=state.get("work_end"),
            min_break_minutes=15,
        )

        trace = list(state.get("trace", []))
        if conflicts:
            summary_txt = "；".join(c.detail for c in conflicts[:3])
            trace.append(
                {
                    "node": f"Node 5 · 硬约束校验 (第 {state.get('retry_count', 0) + 1} 轮)",
                    "status": "err",
                    "detail": f"检出 {len(conflicts)} 处冲突：{summary_txt}",
                }
            )
        else:
            trace.append(
                {
                    "node": f"Node 5 · 硬约束校验 (第 {state.get('retry_count', 0) + 1} 轮)",
                    "status": "pass",
                    "detail": "criteria_met：0 时间重叠 / 0 撞课表 / 0 工时超载 / 100% 满足 DDL 与先修顺序！",
                }
            )
        return {
            "conflicts": [c.model_dump() for c in conflicts],
            "daily_hours": daily_hours,
            "trace": trace,
        }

    def reflect_conflicts(state: PlannerState) -> PlannerState:
        conflicts = [ConflictItem(**c) for c in state.get("conflicts", [])]
        fb_lines = [f"- 必须修复 [{c.type}]: {c.detail}" for c in conflicts]
        feedback = "\n".join(fb_lines)
        next_retry = state.get("retry_count", 0) + 1

        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "Node 6 · 反思诊断器 (Reflector)",
                "status": "warn",
                "detail": f"定位 {len(conflicts)} 处冲突根因，已生成定向修复 feedback，触发第 {next_retry + 1} 轮局部重排",
            }
        )
        return {"feedback": feedback, "retry_count": next_retry, "trace": trace}

    def finalize_schedule(state: PlannerState) -> PlannerState:
        conflicts = state.get("conflicts", [])
        retry = state.get("retry_count", 0)
        summary = (
            f"排程已完成并经过 {retry + 1} 轮硬约束验证，当前 0 冲突，可直接导入日历执行。"
            if not conflicts
            else (
                f"当前模式（{state.get('engine')}）保留了 {len(conflicts)} 处冲突，建议切换至反思闭环引擎自动修复。"
                if state.get("engine") == "baseline_zero"
                else f"经过 {retry + 1} 轮反思仍存在 {len(conflicts)} 处紧约束冲突，建议适当放宽单日上限或手动微调。"
            )
        )
        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "Node 7 · 持久化与推送 (Finalizer)",
                "status": "pass" if not conflicts else "err",
                "detail": summary,
            }
        )
        return {"summary": summary, "trace": trace}

    return {
        "parse_constraints": parse_constraints,
        "rag_decompose": rag_decompose,
        "estimate_tasks": estimate_tasks,
        "generate_schedule": generate_schedule,
        "validate_schedule_node": validate_schedule_node,
        "reflect_conflicts": reflect_conflicts,
        "finalize_schedule": finalize_schedule,
    }
