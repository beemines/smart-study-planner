from __future__ import annotations

from collections import defaultdict
from app.schemas import ConflictItem, FixedSlot, ScheduleBlock


def to_minutes(hhmm: str) -> int:
    h, m = hhmm.strip().split(":")
    return int(h) * 60 + int(m)


def minutes_to_hhmm(total: int) -> str:
    h, m = divmod(total, 60)
    return f"{h:02d}:{m:02d}"


def intervals_overlap(s1: int, e1: int, s2: int, e2: int) -> bool:
    return s1 < e2 and s2 < e1


def validate_schedule(
    blocks: list[ScheduleBlock],
    fixed_slots: list[FixedSlot],
    max_daily_hours: float = 4.0,
    work_start: str | None = None,
    work_end: str | None = None,
    min_break_minutes: int = 0,
) -> tuple[list[ConflictItem], dict[str, float]]:
    """
    Deterministic symbolic hard-constraint validator.
    Checks 5 zero-tolerance rules:
      1. Task-to-task time overlap on the same date
      2. Overlap with locked fixed class / meeting slots
      3. Daily study hours overload (> max_daily_hours)
      4. Scheduled date strictly after task deadline (DDL)
      5. Prerequisite dependency order inversion
    """
    conflicts: list[ConflictItem] = []
    daily_hours: dict[str, float] = defaultdict(float)

    # 1. Task vs Fixed Slots & accumulate daily hours
    for blk in blocks:
        b_start = to_minutes(blk.start_time)
        b_end = to_minutes(blk.end_time)
        if b_end <= b_start:
            conflicts.append(
                ConflictItem(
                    type="overlap",
                    block_ids=[blk.id],
                    detail=f"任务「{blk.title}」起止时间非法 ({blk.start_time}-{blk.end_time})",
                )
            )
            continue

        daily_hours[blk.date] = round(daily_hours[blk.date] + blk.hours, 2)

        if work_start and b_start < to_minutes(work_start):
            conflicts.append(
                ConflictItem(
                    type="out_of_hours",
                    block_ids=[blk.id],
                    detail=f"{blk.date}「{blk.title}」({blk.start_time}) 早于允许开始学习时间 {work_start}",
                )
            )
        if work_end and b_end > to_minutes(work_end):
            conflicts.append(
                ConflictItem(
                    type="out_of_hours",
                    block_ids=[blk.id],
                    detail=f"{blk.date}「{blk.title}」({blk.end_time}) 晚于允许结束学习时间 {work_end}",
                )
            )

        for fx in fixed_slots:
            if fx.date == blk.date and intervals_overlap(
                b_start, b_end, to_minutes(fx.start_time), to_minutes(fx.end_time)
            ):
                conflicts.append(
                    ConflictItem(
                        type="fixed_clash",
                        block_ids=[blk.id],
                        detail=(
                            f"{blk.date} {blk.start_time}-{blk.end_time}「{blk.title}」"
                            f"与固定日程「{fx.title}」({fx.start_time}-{fx.end_time}) 时间重叠"
                        ),
                    )
                )

    # 2. Task vs Task overlap (+ optional minimum break buffer between adjacent study blocks)
    for i in range(len(blocks)):
        a = blocks[i]
        a_s, a_e = to_minutes(a.start_time), to_minutes(a.end_time)
        for j in range(i + 1, len(blocks)):
            b = blocks[j]
            if a.date != b.date:
                continue
            b_s, b_e = to_minutes(b.start_time), to_minutes(b.end_time)
            if intervals_overlap(a_s, a_e, b_s, b_e):
                conflicts.append(
                    ConflictItem(
                        type="overlap",
                        block_ids=[a.id, b.id],
                        detail=(
                            f"{a.date}「{a.title}」({a.start_time}-{a.end_time})"
                            f"与「{b.title}」({b.start_time}-{b.end_time}) 互相重叠"
                        ),
                    )
                )
            elif min_break_minutes > 0:
                gap = max(b_s - a_e, a_s - b_e)
                if 0 <= gap < min_break_minutes:
                    conflicts.append(
                        ConflictItem(
                            type="short_break",
                            block_ids=[a.id, b.id],
                            detail=(
                                f"{a.date}「{a.title}」({a.start_time}-{a.end_time}) 与"
                                f"「{b.title}」({b.start_time}-{b.end_time}) 间隔仅 {gap} 分钟，需至少留出 {min_break_minutes} 分钟休息缓冲"
                            ),
                        )
                    )

    # 3. Daily hours overload
    blocks_by_date: dict[str, list[ScheduleBlock]] = defaultdict(list)
    for blk in blocks:
        blocks_by_date[blk.date].append(blk)

    for dt, hrs in sorted(daily_hours.items()):
        if hrs > max_daily_hours + 1e-6:
            ids = [b.id for b in blocks_by_date[dt]]
            conflicts.append(
                ConflictItem(
                    type="daily_overload",
                    block_ids=ids,
                    detail=f"{dt} 累计排入 {hrs:.1f}h，超出单日学习上限 {max_daily_hours:.1f}h",
                )
            )

    # 4. Deadline violation
    for blk in blocks:
        if blk.ddl and blk.date > blk.ddl:
            conflicts.append(
                ConflictItem(
                    type="after_ddl",
                    block_ids=[blk.id],
                    detail=f"「{blk.title}」被排在 {blk.date}，晚于截止日期 DDL ({blk.ddl})",
                )
            )

    # 5. Prerequisite order inversion
    block_by_task = {blk.task_id: blk for blk in blocks}
    for blk in blocks:
        cur_start_key = (blk.date, to_minutes(blk.start_time))
        for dep_id in blk.depends_on:
            dep_blk = block_by_task.get(dep_id)
            if not dep_blk:
                continue
            dep_end_key = (dep_blk.date, to_minutes(dep_blk.end_time))
            if cur_start_key < dep_end_key:
                conflicts.append(
                    ConflictItem(
                        type="dep_order",
                        block_ids=[dep_blk.id, blk.id],
                        detail=(
                            f"先修顺序倒置：「{blk.title}」({blk.date} {blk.start_time}) "
                            f"早于前置任务「{dep_blk.title}」({dep_blk.date} {dep_blk.end_time}) 结束"
                        ),
                    )
                )

    return conflicts, dict(daily_hours)
