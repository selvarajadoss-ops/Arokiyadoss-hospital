"""SQLite database schema and repository layer for Hospital Assistance."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


class HospitalDatabase:
    """Manages SQLite persistence for hospital entities, RAG chunks, chat, and memories."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured SQLite connection with row access by column name."""
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create database tables and indexes if they do not already exist."""
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS departments (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    category TEXT NOT NULL,
                    floor_wing TEXT NOT NULL,
                    phone_ext TEXT NOT NULL,
                    head_doctor TEXT NOT NULL,
                    operating_hours TEXT NOT NULL,
                    description TEXT NOT NULL,
                    key_services TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS doctors (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    department_id TEXT NOT NULL,
                    specialty TEXT NOT NULL,
                    qualifications TEXT NOT NULL,
                    experience_years INTEGER NOT NULL,
                    consultation_days TEXT NOT NULL,
                    consultation_hours TEXT NOT NULL,
                    room_number TEXT NOT NULL,
                    languages TEXT NOT NULL,
                    consultation_fee INTEGER NOT NULL,
                    bio TEXT NOT NULL,
                    FOREIGN KEY (department_id) REFERENCES departments(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS knowledge_documents (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL,
                    source TEXT NOT NULL,
                    content TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS knowledge_chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding_json TEXT,
                    FOREIGN KEY (document_id) REFERENCES knowledge_documents(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS chat_sessions (
                    id TEXT PRIMARY KEY,
                    patient_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    memories_used_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS patient_memories (
                    id TEXT PRIMARY KEY,
                    patient_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    fact_key TEXT NOT NULL,
                    fact_value TEXT NOT NULL,
                    source_message TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 0.9,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(patient_id, fact_key)
                );

                CREATE TABLE IF NOT EXISTS appointments (
                    id TEXT PRIMARY KEY,
                    patient_id TEXT NOT NULL,
                    patient_name TEXT NOT NULL,
                    phone TEXT NOT NULL,
                    email TEXT NOT NULL DEFAULT '',
                    department_id TEXT NOT NULL,
                    doctor_id TEXT DEFAULT '',
                    preferred_date TEXT NOT NULL,
                    preferred_time_slot TEXT NOT NULL,
                    visit_type TEXT NOT NULL,
                    insurance_provider TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'requested',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (department_id) REFERENCES departments(id)
                );

                CREATE TABLE IF NOT EXISTS message_feedback (
                    message_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    rating TEXT NOT NULL CHECK(rating IN ('up', 'down')),
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (message_id) REFERENCES chat_messages(id) ON DELETE CASCADE,
                    FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_doctors_dept ON doctors(department_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_category ON knowledge_chunks(category);
                CREATE INDEX IF NOT EXISTS idx_sessions_patient ON chat_sessions(patient_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_messages_session ON chat_messages(session_id, created_at ASC);
                CREATE INDEX IF NOT EXISTS idx_memories_patient ON patient_memories(patient_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_appointments_patient ON appointments(patient_id, created_at DESC);
                """
            )

    # --- Departments & Doctors ---

    def upsert_department(self, dept: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO departments (
                    id, name, category, floor_wing, phone_ext,
                    head_doctor, operating_hours, description, key_services
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    category=excluded.category,
                    floor_wing=excluded.floor_wing,
                    phone_ext=excluded.phone_ext,
                    head_doctor=excluded.head_doctor,
                    operating_hours=excluded.operating_hours,
                    description=excluded.description,
                    key_services=excluded.key_services
                """,
                (
                    dept["id"],
                    dept["name"],
                    dept["category"],
                    dept["floor_wing"],
                    dept["phone_ext"],
                    dept["head_doctor"],
                    dept["operating_hours"],
                    dept["description"],
                    json.dumps(dept["key_services"]),
                ),
            )

    def upsert_doctor(self, doc: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO doctors (
                    id, name, department_id, specialty, qualifications,
                    experience_years, consultation_days, consultation_hours,
                    room_number, languages, consultation_fee, bio
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    department_id=excluded.department_id,
                    specialty=excluded.specialty,
                    qualifications=excluded.qualifications,
                    experience_years=excluded.experience_years,
                    consultation_days=excluded.consultation_days,
                    consultation_hours=excluded.consultation_hours,
                    room_number=excluded.room_number,
                    languages=excluded.languages,
                    consultation_fee=excluded.consultation_fee,
                    bio=excluded.bio
                """,
                (
                    doc["id"],
                    doc["name"],
                    doc["department_id"],
                    doc["specialty"],
                    doc["qualifications"],
                    doc["experience_years"],
                    doc["consultation_days"],
                    doc["consultation_hours"],
                    doc["room_number"],
                    json.dumps(doc["languages"]),
                    doc["consultation_fee"],
                    doc["bio"],
                ),
            )

    def list_departments(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM departments ORDER BY name ASC").fetchall()
        results = []
        for r in rows:
            item = dict(r)
            item["key_services"] = json.loads(item["key_services"])
            results.append(item)
        return results

    def list_doctors(self, department_id: str | None = None) -> list[dict[str, Any]]:
        query = """
            SELECT d.*, dept.name AS department_name, dept.floor_wing AS department_location
            FROM doctors d
            JOIN departments dept ON d.department_id = dept.id
        """
        params: tuple[Any, ...] = ()
        if department_id:
            query += " WHERE d.department_id = ?"
            params = (department_id,)
        query += " ORDER BY d.name ASC"
        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        results = []
        for r in rows:
            item = dict(r)
            item["languages"] = json.loads(item["languages"])
            results.append(item)
        return results

    # --- Knowledge Documents & Chunks ---

    def upsert_knowledge_document(self, doc: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO knowledge_documents (id, title, category, source, content, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title=excluded.title,
                    category=excluded.category,
                    source=excluded.source,
                    content=excluded.content,
                    updated_at=excluded.updated_at
                """,
                (
                    doc["id"],
                    doc["title"],
                    doc["category"],
                    doc["source"],
                    doc["content"],
                    utc_now(),
                ),
            )

    def replace_chunks_for_document(
        self, document_id: str, chunks: list[dict[str, Any]]
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                "DELETE FROM knowledge_chunks WHERE document_id = ?", (document_id,)
            )
            conn.executemany(
                """
                INSERT INTO knowledge_chunks (
                    id, document_id, title, category, chunk_index, content, embedding_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c["id"],
                        document_id,
                        c["title"],
                        c["category"],
                        c["chunk_index"],
                        c["content"],
                        json.dumps(c["embedding"]) if c.get("embedding") is not None else None,
                    )
                    for c in chunks
                ],
            )

    def list_knowledge_documents(self, category: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if category:
                rows = conn.execute(
                    "SELECT * FROM knowledge_documents WHERE category = ? ORDER BY title ASC",
                    (category,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM knowledge_documents ORDER BY category ASC, title ASC"
                ).fetchall()
        return [dict(r) for r in rows]

    def list_knowledge_chunks(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM knowledge_chunks ORDER BY document_id, chunk_index"
            ).fetchall()
        results = []
        for r in rows:
            item = dict(r)
            item["embedding"] = (
                json.loads(item["embedding_json"]) if item["embedding_json"] else None
            )
            results.append(item)
        return results

    # --- Chat Sessions & Messages ---

    def ensure_session(
        self, session_id: str, patient_id: str, title: str = "New Consultation"
    ) -> dict[str, Any]:
        now = utc_now()
        with self.connect() as conn:
            existing = conn.execute(
                "SELECT * FROM chat_sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if existing:
                return dict(existing)
            conn.execute(
                """
                INSERT INTO chat_sessions (id, patient_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, patient_id, title, now, now),
            )
            created = conn.execute(
                "SELECT * FROM chat_sessions WHERE id = ?", (session_id,)
            ).fetchone()
            return dict(created)

    def update_session_title(self, session_id: str, title: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE chat_sessions SET title = ?, updated_at = ? WHERE id = ?",
                (title[:80], utc_now(), session_id),
            )

    def list_sessions(self, patient_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT s.*, COUNT(m.id) AS message_count
                FROM chat_sessions s
                LEFT JOIN chat_messages m ON s.id = m.session_id
                WHERE s.patient_id = ?
                GROUP BY s.id
                ORDER BY s.updated_at DESC
                """,
                (patient_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_session(self, session_id: str, patient_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute(
                "DELETE FROM chat_sessions WHERE id = ? AND patient_id = ?",
                (session_id, patient_id),
            )
            return cur.rowcount > 0

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        sources: list[dict[str, Any]] | None = None,
        memories_used: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        msg_id = str(uuid.uuid4())
        now = utc_now()
        sources_json = json.dumps(sources or [])
        memories_json = json.dumps(memories_used or [])
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_messages (
                    id, session_id, role, content, sources_json, memories_used_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (msg_id, session_id, role, content, sources_json, memories_json, now),
            )
            conn.execute(
                "UPDATE chat_sessions SET updated_at = ? WHERE id = ?",
                (now, session_id),
            )
        return {
            "id": msg_id,
            "session_id": session_id,
            "role": role,
            "content": content,
            "sources": sources or [],
            "memories_used": memories_used or [],
            "created_at": now,
        }

    def get_session_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT m.*, f.rating AS feedback_rating
                FROM chat_messages m
                LEFT JOIN message_feedback f ON m.id = f.message_id
                WHERE m.session_id = ?
                ORDER BY m.created_at ASC
                """,
                (session_id,),
            ).fetchall()
        results = []
        for r in rows:
            item = dict(r)
            item["sources"] = json.loads(item.pop("sources_json"))
            item["memories_used"] = json.loads(item.pop("memories_used_json"))
            results.append(item)
        return results

    def pop_last_turn_for_regenerate(self, session_id: str) -> str | None:
        """Delete the latest assistant reply (and return the preceding user message) for regeneration."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id, role, content FROM chat_messages WHERE session_id = ? ORDER BY created_at DESC LIMIT 2",
                (session_id,),
            ).fetchall()
            if not rows:
                return None
            if rows[0]["role"] == "assistant":
                conn.execute("DELETE FROM chat_messages WHERE id = ?", (rows[0]["id"],))
                if len(rows) > 1 and rows[1]["role"] == "user":
                    conn.execute("DELETE FROM chat_messages WHERE id = ?", (rows[1]["id"],))
                    return rows[1]["content"]
                return None
            if rows[0]["role"] == "user":
                conn.execute("DELETE FROM chat_messages WHERE id = ?", (rows[0]["id"],))
                return rows[0]["content"]
        return None

    def set_message_feedback(self, message_id: str, session_id: str, rating: str) -> dict[str, Any]:
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO message_feedback (message_id, session_id, rating, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(message_id) DO UPDATE SET
                    rating=excluded.rating,
                    updated_at=excluded.updated_at
                """,
                (message_id, session_id, rating, now),
            )
        return {"message_id": message_id, "session_id": session_id, "rating": rating, "updated_at": now}

    # --- Persistent Patient Memories ---

    def upsert_memory(
        self,
        patient_id: str,
        category: str,
        fact_key: str,
        fact_value: str,
        source_message: str = "",
        confidence: float = 0.9,
    ) -> dict[str, Any]:
        now = utc_now()
        mem_id = str(uuid.uuid4())
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO patient_memories (
                    id, patient_id, category, fact_key, fact_value,
                    source_message, confidence, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(patient_id, fact_key) DO UPDATE SET
                    category=excluded.category,
                    fact_value=excluded.fact_value,
                    source_message=excluded.source_message,
                    confidence=excluded.confidence,
                    updated_at=excluded.updated_at
                """,
                (
                    mem_id,
                    patient_id,
                    category,
                    fact_key,
                    fact_value,
                    source_message[:240],
                    confidence,
                    now,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM patient_memories WHERE patient_id = ? AND fact_key = ?",
                (patient_id, fact_key),
            ).fetchone()
        return dict(row)

    def list_memories(self, patient_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM patient_memories WHERE patient_id = ? ORDER BY updated_at DESC",
                (patient_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_memory(self, memory_id: str, patient_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute(
                "DELETE FROM patient_memories WHERE id = ? AND patient_id = ?",
                (memory_id, patient_id),
            )
            return cur.rowcount > 0

    def delete_memories_matching(self, patient_id: str, keyword: str) -> int:
        pattern = f"%{keyword.lower()}%"
        with self.connect() as conn:
            cur = conn.execute(
                """
                DELETE FROM patient_memories
                WHERE patient_id = ?
                  AND (LOWER(fact_key) LIKE ? OR LOWER(fact_value) LIKE ? OR LOWER(category) LIKE ?)
                """,
                (patient_id, pattern, pattern, pattern),
            )
            return cur.rowcount

    # --- Appointments ---

    def create_appointment(self, payload: dict[str, Any]) -> dict[str, Any]:
        appt_id = f"APT-{uuid.uuid4().hex[:8].upper()}"
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO appointments (
                    id, patient_id, patient_name, phone, email, department_id,
                    doctor_id, preferred_date, preferred_time_slot, visit_type,
                    insurance_provider, notes, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'confirmed_request', ?)
                """,
                (
                    appt_id,
                    payload["patient_id"],
                    payload["patient_name"],
                    payload["phone"],
                    payload.get("email", ""),
                    payload["department_id"],
                    payload.get("doctor_id", ""),
                    payload["preferred_date"],
                    payload["preferred_time_slot"],
                    payload["visit_type"],
                    payload.get("insurance_provider", ""),
                    payload.get("notes", ""),
                    now,
                ),
            )
            row = conn.execute(
                """
                SELECT a.*, dept.name AS department_name
                FROM appointments a
                JOIN departments dept ON a.department_id = dept.id
                WHERE a.id = ?
                """,
                (appt_id,),
            ).fetchone()
        return dict(row)

    def list_appointments(self, patient_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT a.*, dept.name AS department_name
                FROM appointments a
                JOIN departments dept ON a.department_id = dept.id
                WHERE a.patient_id = ?
                ORDER BY a.created_at DESC
                """,
                (patient_id,),
            ).fetchall()
        return [dict(r) for r in rows]
