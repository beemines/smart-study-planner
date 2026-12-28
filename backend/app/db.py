from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine, func, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

DEFAULT_MYSQL_URL = "mysql+pymysql://root:123456@127.0.0.1:3306/smart_study_planner?charset=utf8mb4"
DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_MYSQL_URL)


class Base(DeclarativeBase):
    pass


class SyllabusDocORM(Base):
    __tablename__ = "syllabus_docs"

    id = Column(String(64), primary_key=True)
    filename = Column(String(255), nullable=False)
    course = Column(String(128), nullable=False, index=True)
    content = Column(Text().with_variant(Text(length=16777215), "mysql"), nullable=False)
    chunk_count = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime, nullable=False, default=datetime.now)


class ScheduleVersionORM(Base):
    __tablename__ = "schedule_versions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    version_label = Column(String(32), nullable=False)
    engine = Column(String(64), nullable=False)
    mode = Column(String(32), nullable=False)
    user_query = Column(Text, nullable=False)
    max_daily_hours = Column(Float, nullable=False, default=4.0)
    fixed_slots_json = Column(Text().with_variant(Text(length=16777215), "mysql"), nullable=False)
    blocks_json = Column(Text().with_variant(Text(length=16777215), "mysql"), nullable=False)
    conflicts_json = Column(Text().with_variant(Text(length=16777215), "mysql"), nullable=False)
    trace_json = Column(Text().with_variant(Text(length=16777215), "mysql"), nullable=False)
    retry_count = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime, nullable=False, default=datetime.now)


def _create_engine_safe(url: str):
    if url.startswith("mysql"):
        return create_engine(url, pool_pre_ping=True, pool_recycle=1800, future=True)
    return create_engine(url, connect_args={"check_same_thread": False}, future=True)


engine = _create_engine_safe(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def _ensure_mysql_database_exists(url: str) -> None:
    """Auto-create the MySQL database if missing (when credentials allow CREATE DATABASE)."""
    if not url.startswith("mysql"):
        return
    try:
        import pymysql
        from sqlalchemy.engine.url import make_url

        parsed = make_url(url)
        db_name = parsed.database
        if not db_name:
            return
        conn = pymysql.connect(
            host=parsed.host or "127.0.0.1",
            port=int(parsed.port or 3306),
            user=parsed.username or "root",
            password=parsed.password or "",
            charset="utf8mb4",
            autocommit=True,
        )
        try:
            with conn.cursor() as cur:
                cur.execute(
                    f"CREATE DATABASE IF NOT EXISTS `{db_name}` "
                    "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
                )
        finally:
            conn.close()
    except Exception:
        # Proceed directly to create_all; if MySQL is unreachable, raise clearly in init_db
        pass


def init_db() -> None:
    _ensure_mysql_database_exists(DATABASE_URL)
    Base.metadata.create_all(bind=engine)


def get_db_dialect() -> str:
    return engine.dialect.name


def save_doc(doc_id: str, filename: str, course: str, content: str, chunk_count: int) -> dict[str, Any]:
    now = datetime.now()
    with SessionLocal() as session:
        existing = session.get(SyllabusDocORM, doc_id)
        if existing:
            existing.filename = filename
            existing.course = course
            existing.content = content
            existing.chunk_count = chunk_count
            existing.created_at = now
        else:
            session.add(
                SyllabusDocORM(
                    id=doc_id,
                    filename=filename,
                    course=course,
                    content=content,
                    chunk_count=chunk_count,
                    created_at=now,
                )
            )
        session.commit()
    return {
        "id": doc_id,
        "filename": filename,
        "course": course,
        "chunk_count": chunk_count,
        "preview": content[:140].replace("\n", " "),
        "created_at": now.isoformat(timespec="seconds"),
    }


def list_docs() -> list[dict[str, Any]]:
    with SessionLocal() as session:
        rows = session.query(SyllabusDocORM).order_by(SyllabusDocORM.created_at.desc()).all()
    return [
        {
            "id": r.id,
            "filename": r.filename,
            "course": r.course,
            "chunk_count": r.chunk_count,
            "preview": r.content[:140].replace("\n", " "),
            "created_at": r.created_at.isoformat(timespec="seconds"),
        }
        for r in rows
    ]


def list_docs_full() -> list[dict[str, Any]]:
    with SessionLocal() as session:
        rows = session.query(SyllabusDocORM).all()
    return [
        {"id": r.id, "filename": r.filename, "course": r.course, "content": r.content}
        for r in rows
    ]


def save_schedule_version(
    engine_name: str,
    mode: str,
    user_query: str,
    max_daily_hours: float,
    fixed_slots: list[dict[str, Any]],
    blocks: list[dict[str, Any]],
    conflicts: list[dict[str, Any]],
    trace: list[dict[str, Any]],
    retry_count: int,
) -> dict[str, Any]:
    now = datetime.now()
    with SessionLocal() as session:
        cnt = session.query(func.count(ScheduleVersionORM.id)).scalar() or 0
        label = f"v{cnt + 1}"
        row = ScheduleVersionORM(
            version_label=label,
            engine=engine_name,
            mode=mode,
            user_query=user_query,
            max_daily_hours=max_daily_hours,
            fixed_slots_json=json.dumps(fixed_slots, ensure_ascii=False),
            blocks_json=json.dumps(blocks, ensure_ascii=False),
            conflicts_json=json.dumps(conflicts, ensure_ascii=False),
            trace_json=json.dumps(trace, ensure_ascii=False),
            retry_count=retry_count,
            created_at=now,
        )
        session.add(row)
        session.commit()
        session.refresh(row)
        return {
            "id": row.id,
            "version_label": row.version_label,
            "created_at": row.created_at.isoformat(timespec="seconds"),
        }


def list_schedule_versions(limit: int = 10) -> list[dict[str, Any]]:
    with SessionLocal() as session:
        rows = (
            session.query(ScheduleVersionORM)
            .order_by(ScheduleVersionORM.id.desc())
            .limit(limit)
            .all()
        )
    return [
        {
            "id": r.id,
            "version_label": r.version_label,
            "engine": r.engine,
            "mode": r.mode,
            "user_query": r.user_query,
            "max_daily_hours": r.max_daily_hours,
            "fixed_slots": json.loads(r.fixed_slots_json),
            "blocks": json.loads(r.blocks_json),
            "conflicts": json.loads(r.conflicts_json),
            "trace": json.loads(r.trace_json),
            "retry_count": r.retry_count,
            "created_at": r.created_at.isoformat(timespec="seconds"),
        }
        for r in rows
    ]


def update_latest_blocks(
    blocks: list[dict[str, Any]],
    conflicts: list[dict[str, Any]],
    max_daily_hours: Optional[float] = None,
) -> Optional[int]:
    with SessionLocal() as session:
        row = session.query(ScheduleVersionORM).order_by(ScheduleVersionORM.id.desc()).first()
        if not row:
            return None
        row.blocks_json = json.dumps(blocks, ensure_ascii=False)
        row.conflicts_json = json.dumps(conflicts, ensure_ascii=False)
        if max_daily_hours is not None:
            row.max_daily_hours = max_daily_hours
        session.commit()
        return int(row.id)


def update_latest_fixed_slots(
    fixed_slots: list[dict[str, Any]],
    conflicts: list[dict[str, Any]],
    max_daily_hours: Optional[float] = None,
) -> Optional[int]:
    with SessionLocal() as session:
        row = session.query(ScheduleVersionORM).order_by(ScheduleVersionORM.id.desc()).first()
        if not row:
            return None
        row.fixed_slots_json = json.dumps(fixed_slots, ensure_ascii=False)
        row.conflicts_json = json.dumps(conflicts, ensure_ascii=False)
        if max_daily_hours is not None:
            row.max_daily_hours = max_daily_hours
        session.commit()
        return int(row.id)
