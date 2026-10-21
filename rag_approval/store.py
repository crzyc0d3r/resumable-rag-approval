"""Transactional simulated publication sink, separate from ADK session storage."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3


def publication_key(answer: str, citation_ids: list[str]) -> str:
    value = json.dumps({"answer": answer, "citation_ids": sorted(citation_ids)},
                       sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class Store:
    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        self.path = directory / "publication.sqlite3"
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS requests (
                    session_id TEXT PRIMARY KEY, publication_key TEXT NOT NULL,
                    payload TEXT NOT NULL, status TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS deliveries (
                    publication_key TEXT PRIMARY KEY, payload TEXT NOT NULL);
            """)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=60)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA synchronous=FULL")
        return db

    def pending(self, session_id: str, answer: str, citation_ids: list[str]) -> dict:
        payload = json.dumps({"answer": answer, "citation_ids": citation_ids}, sort_keys=True)
        key = publication_key(answer, citation_ids)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT OR IGNORE INTO requests VALUES (?, ?, ?, 'pending')",
                       (session_id, key, payload))
            row = db.execute("SELECT * FROM requests WHERE session_id=?", (session_id,)).fetchone()
            if row["publication_key"] != key or row["payload"] != payload:
                raise ValueError("The frozen publication draft cannot be changed")
        return dict(row)

    def get(self, session_id: str):
        with self.connect() as db:
            row = db.execute("SELECT * FROM requests WHERE session_id=?", (session_id,)).fetchone()
            return dict(row) if row else None

    def decide(self, session_id: str, approve: bool, before_commit=None) -> str:
        """Commit decision and local side effect together; callback supports fault tests."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM requests WHERE session_id=?", (session_id,)).fetchone()
            if not row:
                raise ValueError("No pending draft for session")
            if row["status"] != "pending":
                return "already_published" if row["status"] == "published" else "rejected"
            status = "rejected"
            if approve:
                inserted = db.execute("INSERT OR IGNORE INTO deliveries VALUES (?, ?)",
                                      (row["publication_key"], row["payload"])).rowcount
                status = "published" if inserted else "already_published"
            db.execute("UPDATE requests SET status=? WHERE session_id=?",
                       ("published" if approve else "rejected", session_id))
            if before_commit:
                before_commit()
        return status

    @contextmanager
    def decision_lock(self):
        """Serialize CLI writers across processes; OS releases SQLite locks on death."""
        with sqlite3.connect(self.directory / "decision-lock.sqlite3", timeout=60) as lock:
            lock.execute("BEGIN IMMEDIATE")
            yield

    def deliveries(self) -> list[dict]:
        with self.connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM deliveries ORDER BY publication_key")]
