from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


DifficultyLevel = Literal["easy", "medium", "hard"]
ConflictType = Literal[
    "overlap",
    "fixed_clash",
    "daily_overload",
    "after_ddl",
    "dep_order",
    "out_of_hours",
    "short_break",
]


class FixedSlot(BaseModel):
    id: str
    date: str = Field(..., description="YYYY-MM-DD")
    start_time: str = Field(..., description="HH:MM")
    end_time: str = Field(..., description="HH:MM")
    title: str
    is_new: bool = False


class SubTask(BaseModel):
    id: str
    course: str
    title: str
    depends_on: list[str] = Field(default_factory=list)
    difficulty: DifficultyLevel = "medium"
    est_hours: float = Field(1.5, ge=0.5, le=12.0)
    confidence: float = Field(0.88, ge=0.0, le=1.0)
    ddl: str = Field(..., description="YYYY-MM-DD")
    status: Literal["todo", "done"] = "todo"
    rag_excerpt: str = ""
    rag_source: str = ""
    rag_similarity: float = 0.0


class ScheduleBlock(BaseModel):
    id: str
    task_id: str
    course: str
    title: str
    date: str = Field(..., description="YYYY-MM-DD")
    start_time: str = Field(..., description="HH:MM")
    end_time: str = Field(..., description="HH:MM")
    hours: float = Field(..., ge=0.5, le=12.0)
    difficulty: DifficultyLevel = "medium"
    confidence: float = 0.88
    ddl: str = ""
    depends_on: list[str] = Field(default_factory=list)
    rag_excerpt: str = ""
    rag_source: str = ""
    rag_similarity: float = 0.0
    is_done: bool = False
    is_locked: bool = False
    is_moved: bool = False


class ConflictItem(BaseModel):
    type: ConflictType
    block_ids: list[str] = Field(default_factory=list)
    detail: str


class PlanRequest(BaseModel):
    user_query: str
    mode: Literal["plan", "replan"] = "plan"
    engine: Literal["ours_api", "ours_lora", "baseline_zero"] = "ours_api"
    start_date: str = "2026-01-05"
    end_date: str = "2026-01-09"
    max_daily_hours: float = Field(4.0, ge=1.0, le=12.0)
    work_start: str = "08:30"
    work_end: str = "22:30"
    fixed_slots: list[FixedSlot] = Field(default_factory=list)
    existing_blocks: list[ScheduleBlock] = Field(default_factory=list)
    active_doc_ids: list[str] = Field(default_factory=list)


class ValidateRequest(BaseModel):
    blocks: list[ScheduleBlock]
    fixed_slots: list[FixedSlot]
    max_daily_hours: float = 4.0


class ValidateResponse(BaseModel):
    passed: bool
    conflicts: list[ConflictItem]
    daily_hours: dict[str, float]


class BlockPatchRequest(BaseModel):
    date: Optional[str] = None
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    hours: Optional[float] = None
    is_done: Optional[bool] = None
    is_locked: Optional[bool] = None
    max_daily_hours: Optional[float] = None


class SyllabusDocInfo(BaseModel):
    id: str
    filename: str
    course: str
    chunk_count: int
    preview: str
    created_at: str
