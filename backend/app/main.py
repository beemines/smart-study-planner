from __future__ import annotations

import json
import os
import time
import uuid
from datetime import date, timedelta
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse

from dotenv import load_dotenv

load_dotenv()

from app import db
from app.agent.graph import stream_planner_events
from app.agent.validator import validate_schedule
from app.ml.estimator import TaskEstimatorService
from app.rag.vector_store import DEFAULT_SYLLABI, SyllabusVectorStore
from app.schemas import (
    BlockPatchRequest,
    FixedSlot,
    PlanRequest,
    ScheduleBlock,
    ValidateRequest,
    ValidateResponse,
)

app = FastAPI(title="Smart Study Planner API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

USE_LOCAL_BGE = os.getenv("ENABLE_LOCAL_BGE", "0") == "1"
estimator = TaskEstimatorService()
# Reuse the already-loaded BAAI/bge-small-zh-v1.5 model instance from estimator to save RAM & startup time
vector_store = SyllabusVectorStore(use_bge=USE_LOCAL_BGE, shared_embedder=estimator.embedder if USE_LOCAL_BGE else None)


@app.on_event("startup")
def on_startup() -> None:
    db.init_db()
    existing = db.list_docs()
    if not existing:
        for doc_id, fname, course, content in DEFAULT_SYLLABI:
            cnt = vector_store.add_document(doc_id, fname, course, content)
            db.save_doc(doc_id, fname, course, content, cnt)
    else:
        for r in db.list_docs_full():
            vector_store.add_document(r["id"], r["filename"], r["course"], r["content"])


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "database": db.get_db_dialect(),
        "rag_backend": vector_store.backend_name,
        "estimator_backend": estimator.status_label,
        "llm_configured": bool(
            os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
        ),
    }


@app.get("/api/demo-presets")
def demo_presets(start_date: str | None = None):
    today = date.today()
    monday = date.fromisoformat(start_date) if start_date else (today - timedelta(days=today.weekday()))
    d = [(monday + timedelta(days=i)).isoformat() for i in range(5)]
    fixed = [
        FixedSlot(id="f1", date=d[0], start_time="14:00", end_time="16:00", title="计算机网络（固定课表）").model_dump(),
        FixedSlot(id="f2", date=d[1], start_time="10:00", end_time="12:00", title="软件工程（固定课表）").model_dump(),
        FixedSlot(id="f3", date=d[2], start_time="14:00", end_time="16:00", title="形势与政策（固定课表）").model_dump(),
        FixedSlot(id="f4", date=d[3], start_time="10:00", end_time="12:00", title="计算机网络（固定课表）").model_dump(),
    ]
    return {
        "start_date": d[0],
        "end_date": d[4],
        "fixed_slots": fixed,
        "presets": [
            {
                "id": "sprint",
                "label": "双科期末冲刺",
                "mode": "plan",
                "query": "本周三考深度学习、周五考操作系统，每天最多学 4.5 小时，深度学习基础偏弱想多排点，避开固定课表。",
            },
            {
                "id": "replan",
                "label": "周三突发动态重排",
                "mode": "replan",
                "query": "周三晚 19:00-21:00 临时要开班会，且周五前新增一份操作系统内存管理实验报告，请锁定已完成任务局部重排。",
            },
        ],
    }


@app.get("/api/docs")
def get_docs():
    return {"docs": db.list_docs(), "rag_backend": vector_store.backend_name}


@app.post("/api/docs/upload")
async def upload_doc(file: UploadFile = File(...), course: str = Form("深度学习")):
    raw = await file.read()
    filename = file.filename or "syllabus.txt"
    text = ""
    if filename.lower().endswith(".pdf"):
        try:
            import io
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(raw))
            text = "\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception:
            try:
                import fitz  # PyMuPDF fallback

                pdf = fitz.open(stream=raw, filetype="pdf")
                text = "\n".join(page.get_text() for page in pdf)
            except Exception:
                text = raw.decode("utf-8", errors="ignore")
    else:
        text = raw.decode("utf-8", errors="ignore")

    if not text.strip():
        raise HTTPException(status_code=400, detail="无法从文件中提取文本内容")

    doc_id = f"doc_{uuid.uuid4().hex[:8]}"
    chunk_count = vector_store.add_document(doc_id, filename, course, text)
    info = db.save_doc(doc_id, filename, course, text, chunk_count)
    return {"doc": info, "rag_backend": vector_store.backend_name}


@app.post("/api/plan/stream")
def plan_stream(req: PlanRequest):
    initial_state = {
        "user_query": req.user_query,
        "mode": req.mode,
        "engine": req.engine,
        "start_date": req.start_date,
        "end_date": req.end_date,
        "max_daily_hours": req.max_daily_hours,
        "work_start": req.work_start,
        "work_end": req.work_end,
        "fixed_slots": [f.model_dump() for f in req.fixed_slots],
        "existing_blocks": [b.model_dump() for b in req.existing_blocks],
        "active_doc_ids": req.active_doc_ids,
        "trace": [],
    }

    def event_gen():
        final_state = initial_state
        for node_name, st in stream_planner_events(initial_state, vector_store, estimator):
            final_state = st
            latest_trace = st["trace"][-1] if st.get("trace") else {"node": node_name, "status": "ok", "detail": ""}
            payload = {"type": "trace", "node": node_name, "event": latest_trace}
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            time.sleep(0.12)  # Slight pacing so SSE trajectory cards stream smoothly in UI

        saved = db.save_schedule_version(
            engine_name=req.engine,
            mode=req.mode,
            user_query=req.user_query,
            max_daily_hours=final_state.get("max_daily_hours", req.max_daily_hours),
            fixed_slots=final_state.get("fixed_slots", []),
            blocks=final_state.get("draft_blocks", []),
            conflicts=final_state.get("conflicts", []),
            trace=final_state.get("trace", []),
            retry_count=final_state.get("retry_count", 0),
        )
        done_payload = {
            "type": "final",
            "version": saved,
            "max_daily_hours": final_state.get("max_daily_hours", req.max_daily_hours),
            "fixed_slots": final_state.get("fixed_slots", []),
            "blocks": final_state.get("draft_blocks", []),
            "conflicts": final_state.get("conflicts", []),
            "daily_hours": final_state.get("daily_hours", {}),
            "retry_count": final_state.get("retry_count", 0),
            "summary": final_state.get("summary", ""),
        }
        yield f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.post("/api/validate", response_model=ValidateResponse)
def validate_endpoint(req: ValidateRequest):
    conflicts, daily_hours = validate_schedule(req.blocks, req.fixed_slots, req.max_daily_hours)
    return ValidateResponse(passed=len(conflicts) == 0, conflicts=conflicts, daily_hours=daily_hours)


@app.get("/api/schedules/versions")
def get_versions():
    return {"versions": db.list_schedule_versions(limit=10)}


@app.patch("/api/blocks/{block_id}")
def patch_block(block_id: str, patch: BlockPatchRequest):
    versions = db.list_schedule_versions(limit=1)
    if not versions:
        raise HTTPException(status_code=404, detail="暂无排程记录")
    latest = versions[0]
    blocks = [ScheduleBlock(**b) for b in latest["blocks"]]
    fixed = [FixedSlot(**f) for f in latest["fixed_slots"]]

    target = next((b for b in blocks if b.id == block_id), None)
    if not target:
        raise HTTPException(status_code=404, detail=f"未找到任务块 {block_id}")

    patch_data = patch.model_dump(exclude_none=True)
    effective_max_hours = patch_data.pop("max_daily_hours", None) or latest["max_daily_hours"]
    for field, val in patch_data.items():
        setattr(target, field, val)

    conflicts, daily_hours = validate_schedule(blocks, fixed, effective_max_hours)
    db.update_latest_blocks(
        [b.model_dump() for b in blocks],
        [c.model_dump() for c in conflicts],
        max_daily_hours=effective_max_hours,
    )
    return {
        "block": target.model_dump(),
        "conflicts": [c.model_dump() for c in conflicts],
        "daily_hours": daily_hours,
    }


@app.put("/api/fixed-slots")
def replace_fixed_slots(slots: list[FixedSlot], max_daily_hours: float | None = None):
    versions = db.list_schedule_versions(limit=1)
    fixed_dicts = [s.model_dump() for s in slots]
    if not versions:
        return {"fixed_slots": fixed_dicts, "conflicts": [], "daily_hours": {}}
    latest = versions[0]
    effective_max = max_daily_hours if max_daily_hours is not None else latest["max_daily_hours"]
    blocks = [ScheduleBlock(**b) for b in latest["blocks"]]
    conflicts, daily_hours = validate_schedule(blocks, slots, effective_max)
    db.update_latest_fixed_slots(fixed_dicts, [c.model_dump() for c in conflicts], max_daily_hours=effective_max)
    return {
        "fixed_slots": fixed_dicts,
        "conflicts": [c.model_dump() for c in conflicts],
        "daily_hours": daily_hours,
    }


@app.get("/api/export/ics", response_class=PlainTextResponse)
def export_ics():
    versions = db.list_schedule_versions(limit=1)
    if not versions:
        raise HTTPException(status_code=404, detail="暂无可导出的排程")
    latest = versions[0]
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//SmartStudyPlanner//CN"]
    for b in latest["blocks"]:
        dt = b["date"].replace("-", "")
        st = b["start_time"].replace(":", "") + "00"
        en = b["end_time"].replace(":", "") + "00"
        lines.extend(
            [
                "BEGIN:VEVENT",
                f"UID:{b['id']}@smart-study-planner",
                f"SUMMARY:[{b['course']}] {b['title']} ({b['difficulty']})",
                f"DESCRIPTION:{b.get('rag_excerpt', '')}",
                f"DTSTART:{dt}T{st}",
                f"DTEND:{dt}T{en}",
                "END:VEVENT",
            ]
        )
    lines.append("END:VCALENDAR")
    return PlainTextResponse(
        content="\r\n".join(lines),
        media_type="text/calendar; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="study_plan_{latest["version_label"]}.ics"'},
    )
