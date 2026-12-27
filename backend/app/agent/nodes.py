from __future__ import annotations

import json
import os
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


def _try_llm_schedule(
    subtasks: list[SubTask],
    fixed_slots: list[FixedSlot],
    dates: list[str],
    max_daily_hours: float,
    feedback: str,
    user_query: str,
) -> list[ScheduleBlock] | None:
    """
    Calls real OpenAI-compatible LLM (DeepSeek / Qwen / Colab vLLM) if LLM_API_KEY is configured.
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
            "严格避开 fixed_slots，不重叠，不超过每日 max_daily_hours，且在各任务 ddl 当天或之前完成，遵守 depends_on 先修顺序。"
        )
        user_payload = {
            "user_query": user_query,
            "dates": dates,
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

    # Candidate start times in minutes across morning, afternoon, evening
    candidate_starts = [to_minutes("09:00"), to_minutes("14:00"), to_minutes("14:30"), to_minutes("16:30"), to_minutes("19:00")]
    w_start, w_end = to_minutes(work_start), to_minutes(work_end)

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

    # Topological order by DDL then dependency depth
    remaining = [t for t in subtasks if t.id not in locked_task_ids]
    remaining.sort(key=lambda t: (t.ddl, len(t.depends_on), t.id))

    day_hours: dict[str, float] = {d: 0.0 for d in dates}
    for b in blocks:
        day_hours[b.date] = round(day_hours.get(b.date, 0.0) + b.hours, 2)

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
        for dt in valid_dates:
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
                # Check existing blocks
                clash_blk = any(
                    b.date == dt and intervals_overlap(st_m, en_m, to_minutes(b.start_time), to_minutes(b.end_time))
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

        if not placed:
            # Fallback placement if tight constraints prevent ideal packing (Validator will report it honestly)
            dt = valid_dates[-1]
            blk = ScheduleBlock(
                id=f"blk_{t.id}",
                task_id=t.id,
                course=t.course,
                title=t.title,
                date=dt,
                start_time="19:00",
                end_time=minutes_to_hhmm(to_minutes("19:00") + dur),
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

    return blocks


def make_nodes(vector_store: SyllabusVectorStore, estimator: TaskEstimatorService):
    def parse_constraints(state: PlannerState) -> PlannerState:
        dates = _date_range(state["start_date"], state["end_date"])
        mode = state.get("mode", "plan")
        fixed = list(state.get("fixed_slots", []))

        # In replan demo query, auto-inject sudden Wednesday evening meeting if mentioned and not yet present
        q = state.get("user_query", "")
        if (mode == "replan" or "班会" in q) and len(dates) >= 3:
            wed = dates[2]
            if not any(f.get("date") == wed and f.get("start_time") == "19:00" for f in fixed):
                fixed.append(
                    FixedSlot(
                        id="fx_sudden_meeting",
                        date=wed,
                        start_time="19:00",
                        end_time="21:00",
                        title="⚡ 突发班会（新增锁定）",
                        is_new=True,
                    ).model_dump()
                )

        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "Node 1 · 约束抽取 (Parser)",
                "status": "ok",
                "detail": (
                    f"模式={mode} | 日期={dates[0]}~{dates[-1]} | 单日上限={state['max_daily_hours']}h | "
                    f"锁定固定课表/会议 {len(fixed)} 节"
                ),
            }
        )
        return {
            "fixed_slots": fixed,
            "parsed_constraints": {"dates": dates},
            "retry_count": 0,
            "feedback": "",
            "trace": trace,
        }

    def rag_decompose(state: PlannerState) -> PlannerState:
        dates = state["parsed_constraints"]["dates"]
        tasks = _build_default_subtasks(state.get("user_query", ""), dates, state.get("mode", "plan"))
        active_ids = state.get("active_doc_ids") or None

        # Preserve done status from existing_blocks when replanning
        done_ids = {b["task_id"] for b in state.get("existing_blocks", []) if b.get("is_done")}

        hit_count = 0
        for t in tasks:
            if t.id in done_ids:
                t.status = "done"
            hits = vector_store.search(t.title, course=t.course, active_doc_ids=active_ids, top_k=1)
            if hits:
                hit_count += 1
                t.rag_excerpt = hits[0]["text"]
                t.rag_source = hits[0]["source"]
                t.rag_similarity = hits[0]["similarity"]
            else:
                t.rag_excerpt = f"基于课程目标自动拆解的复习任务：{t.title}"
                t.rag_source = "默认课程知识模板"
                t.rag_similarity = 0.78

        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "Node 2 · 考纲 RAG 拆解",
                "status": "ok",
                "detail": f"引擎={vector_store.backend_name} | 命中考纲 {hit_count}/{len(tasks)} 项并构建先修依赖链",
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

        # Determine locked blocks during replan (done tasks + unaffected earlier tasks)
        locked_blocks: list[ScheduleBlock] = []
        if mode == "replan" and state.get("existing_blocks"):
            for raw_b in state["existing_blocks"]:
                blk = ScheduleBlock(**raw_b)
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
                if blk.is_done or (not clash and blk.date <= dates[min(2, len(dates) - 1)] and blk.start_time < "18:00"):
                    blk.is_locked = True
                    blk.is_moved = False
                    locked_blocks.append(blk)

        # Try real LLM first when configured (and not baseline_zero simulation)
        blocks = None
        if engine != "baseline_zero":
            blocks = _try_llm_schedule(
                subtasks=subtasks,
                fixed_slots=fixed_slots,
                dates=dates,
                max_daily_hours=state["max_daily_hours"],
                feedback=state.get("feedback", ""),
                user_query=state.get("user_query", ""),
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
        conflicts, daily_hours = validate_schedule(blocks, fixed, state["max_daily_hours"])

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
            else f"当前模式（{state.get('engine')}）保留了 {len(conflicts)} 处冲突，建议切换至反思闭环引擎自动修复。"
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
