"""
Automated API & Constraint Validator Test Suite (pytest)
Run from `backend/`:
    pytest tests/test_api.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from app.main import app
from app.agent.validator import validate_schedule
from app.schemas import FixedSlot, ScheduleBlock

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["database"] in ("mysql", "sqlite")


def test_validator_detects_all_hard_constraints():
    fixed = [
        FixedSlot(id="fx1", date="2026-12-28", start_time="14:00", end_time="16:00", title="计算机网络"),
    ]
    blocks = [
        # Clashes with fixed slot fx1
        ScheduleBlock(
            id="b1", task_id="t1", course="高数", title="极限与连续",
            date="2026-12-28", start_time="14:30", end_time="16:30", hours=2.0, ddl="2026-12-28",
        ),
        # Overlaps with b1 + pushes daily hours to 5.0h (> 4.0h overload)
        ScheduleBlock(
            id="b2", task_id="t2", course="高数", title="导数与微分",
            date="2026-12-28", start_time="15:30", end_time="18:30", hours=3.0, ddl="2026-12-28",
            depends_on=["t3"],
        ),
        # Scheduled AFTER ddl AND after its dependent t2 -> triggers after_ddl + dep_order
        ScheduleBlock(
            id="b3", task_id="t3", course="高数", title="基础概念前置",
            date="2026-12-30", start_time="09:00", end_time="10:00", hours=1.0, ddl="2026-12-29",
        ),
    ]
    conflicts, daily_hours = validate_schedule(blocks, fixed, max_daily_hours=4.0)
    found_types = {c.type for c in conflicts}
    assert "fixed_clash" in found_types
    assert "overlap" in found_types
    assert "daily_overload" in found_types
    assert "after_ddl" in found_types
    assert "dep_order" in found_types
    assert daily_hours["2026-12-28"] == 5.0


def test_validate_api_clean_schedule():
    payload = {
        "max_daily_hours": 4.0,
        "fixed_slots": [
            {"id": "fx1", "date": "2026-12-28", "start_time": "14:00", "end_time": "16:00", "title": "物理课"}
        ],
        "blocks": [
            {
                "id": "b1", "task_id": "t1", "course": "高等数学", "title": "多元微积分复习",
                "date": "2026-12-28", "start_time": "09:00", "end_time": "11:00", "hours": 2.0, "ddl": "2026-12-30",
            },
            {
                "id": "b2", "task_id": "t2", "course": "高等数学", "title": "真题演练",
                "date": "2026-12-28", "start_time": "19:00", "end_time": "21:00", "hours": 2.0, "ddl": "2026-12-30",
                "depends_on": ["t1"],
            },
        ],
    }
    resp = client.post("/api/validate", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["passed"] is True
    assert data["conflicts"] == []
    assert data["daily_hours"]["2026-12-28"] == 4.0


def test_demo_presets_align_with_start_date():
    resp = client.get("/api/demo-presets?start_date=2026-12-28")
    assert resp.status_code == 200
    data = resp.json()
    assert data["start_date"] == "2026-12-28"
    assert data["end_date"] == "2027-01-01"
    assert len(data["fixed_slots"]) == 4
    assert data["fixed_slots"][0]["date"] == "2026-12-28"


def test_fixed_slots_do_not_consume_daily_study_limit():
    # Even with 6 hours of fixed classes on the same day, 4.0h of study blocks must pass max_daily_hours=4.0
    fixed = [
        FixedSlot(id="fx1", date="2026-12-28", start_time="08:00", end_time="12:00", title="上午满课"),
        FixedSlot(id="fx2", date="2026-12-28", start_time="14:00", end_time="16:00", title="下午固定课"),
    ]
    blocks = [
        ScheduleBlock(
            id="b1", task_id="t1", course="编译原理", title="词法分析",
            date="2026-12-28", start_time="16:15", end_time="18:15", hours=2.0, ddl="2026-12-30",
        ),
        ScheduleBlock(
            id="b2", task_id="t2", course="编译原理", title="语法分析",
            date="2026-12-28", start_time="19:00", end_time="21:00", hours=2.0, ddl="2026-12-30",
            depends_on=["t1"],
        ),
    ]
    conflicts, daily_hours = validate_schedule(blocks, fixed, max_daily_hours=4.0, min_break_minutes=15)
    assert conflicts == []
    assert daily_hours["2026-12-28"] == 4.0


def test_local_solver_zero_clash_under_dense_fixed_and_3_5h_tasks():
    from app.agent.nodes import _pack_schedule_locally
    from app.schemas import SubTask

    dates = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09"]
    fixed = [
        FixedSlot(id="f1", date="2026-01-05", start_time="10:00", end_time="12:00", title="概率论"),
        FixedSlot(id="f2", date="2026-01-05", start_time="14:00", end_time="16:00", title="计算机网络"),
        FixedSlot(id="f3", date="2026-01-06", start_time="10:00", end_time="12:00", title="软件工程"),
        FixedSlot(id="f4", date="2026-01-07", start_time="14:00", end_time="16:00", title="形式与政策"),
        FixedSlot(id="f5", date="2026-01-08", start_time="10:00", end_time="12:00", title="计算机网络"),
        FixedSlot(id="f6", date="2026-01-08", start_time="16:30", end_time="18:30", title="实验课"),
    ]
    subtasks = [
        SubTask(id="t1", course="深度学习", title="反向传播", est_hours=2.5, ddl="2026-01-07"),
        SubTask(id="t2", course="深度学习", title="CNN与ResNet", est_hours=2.0, depends_on=["t1"], ddl="2026-01-07"),
        SubTask(id="t3", course="深度学习", title="深度学习真题模拟", est_hours=3.5, depends_on=["t2"], ddl="2026-01-07"),
        SubTask(id="t4", course="操作系统", title="进程调度", est_hours=2.0, ddl="2026-01-09"),
        SubTask(id="t5", course="操作系统", title="虚拟内存", est_hours=2.5, depends_on=["t4"], ddl="2026-01-09"),
        SubTask(id="t6", course="操作系统", title="操作系统真题冲刺", est_hours=3.5, depends_on=["t5"], ddl="2026-01-09"),
    ]
    blocks = _pack_schedule_locally(
        subtasks=subtasks,
        fixed_slots=fixed,
        locked_blocks=[],
        dates=dates,
        max_daily_hours=4.0,
        work_start="08:30",
        work_end="22:30",
    )
    conflicts, _ = validate_schedule(blocks, fixed, max_daily_hours=4.0, work_start="08:30", work_end="22:30", min_break_minutes=15)
    clash_confs = [c for c in conflicts if c.type in ("overlap", "fixed_clash")]
    assert clash_confs == []
    assert conflicts == []


def test_rag_blocks_cross_course_os_leakage_into_dl():
    from app.rag.vector_store import DEFAULT_SYLLABI, SyllabusVectorStore

    vs = SyllabusVectorStore(use_bge=False)
    for doc_id, fn, course, content in DEFAULT_SYLLABI:
        vs.add_document(doc_id, fn, course, content)

    # Known mismatched course queries must NEVER leak OS chunks into Deep Learning
    assert vs.search("进程调度与同步互斥", course="深度学习", top_k=3) == []
    assert vs.search("死锁银行家算法安全性序列", course="深度学习", top_k=3) == []
    # Same-course genuine query must hit cleanly
    dl_hits = vs.search("CNN 卷积神经网络 ResNet 残差", course="深度学习", top_k=1)
    assert len(dl_hits) == 1
    assert dl_hits[0]["course"] == "深度学习"
