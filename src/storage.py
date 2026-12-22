"""SQLite persistence for multi-turn research threads, turns, and cited sources."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.extractor import SourceDocument


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _format_apa_reference(source: dict[str, Any]) -> str:
    """Format a source dictionary as an APA 7th Edition reference entry."""
    author = (source.get("author") or "").strip()
    date_raw = (source.get("published_date") or "").strip()
    year = date_raw[:4] if len(date_raw) >= 4 and date_raw[:4].isdigit() else "n.d."
    title = (source.get("title") or source.get("url") or "Untitled").strip()
    domain = (source.get("domain") or "").strip()
    url = (source.get("url") or "").strip()

    if author:
        return f"{author} ({year}). {title}. *{domain}*. {url}"
    return f"{title}. ({year}). *{domain}*. {url}"


class ThreadStore:
    """SQLite-backed store for research threads, turns, and per-turn sources."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS threads (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS turns (
                    id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
                    query TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    followups_json TEXT NOT NULL DEFAULT '[]',
                    metrics_json TEXT NOT NULL DEFAULT '{}',
                    report_filename TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sources (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    turn_id TEXT NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
                    idx INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    url TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    snippet TEXT NOT NULL,
                    excerpt TEXT NOT NULL,
                    author TEXT,
                    published_date TEXT,
                    provider TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_turns_thread_id ON turns(thread_id);
                CREATE INDEX IF NOT EXISTS idx_sources_turn_id ON sources(turn_id);
                """
            )

    def create_thread(self, title: str = "New Research") -> dict[str, Any]:
        thread_id = uuid.uuid4().hex[:12]
        now = _now_iso()
        clean_title = (title or "New Research").strip()[:120]
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO threads (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (thread_id, clean_title, now, now),
            )
        return {
            "id": thread_id,
            "title": clean_title,
            "created_at": now,
            "updated_at": now,
            "turn_count": 0,
        }

    def update_thread_title(self, thread_id: str, title: str) -> None:
        clean_title = title.strip()[:120]
        with self._connect() as conn:
            conn.execute(
                "UPDATE threads SET title = ?, updated_at = ? WHERE id = ?",
                (clean_title, _now_iso(), thread_id),
            )

    def list_threads(self, query: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if query and query.strip():
                pattern = f"%{query.strip()}%"
                rows = conn.execute(
                    """
                    SELECT t.id, t.title, t.created_at, t.updated_at,
                           COUNT(tu.id) AS turn_count
                    FROM threads t
                    LEFT JOIN turns tu ON tu.thread_id = t.id
                    WHERE t.title LIKE ? OR tu.query LIKE ?
                    GROUP BY t.id
                    ORDER BY t.updated_at DESC
                    """,
                    (pattern, pattern),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT t.id, t.title, t.created_at, t.updated_at,
                           COUNT(tu.id) AS turn_count
                    FROM threads t
                    LEFT JOIN turns tu ON tu.thread_id = t.id
                    GROUP BY t.id
                    ORDER BY t.updated_at DESC
                    """
                ).fetchall()
        return [dict(r) for r in rows]

    def get_thread(self, thread_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, title, created_at, updated_at FROM threads WHERE id = ?",
                (thread_id,),
            ).fetchone()
            if not row:
                return None

            turn_rows = conn.execute(
                """
                SELECT id, thread_id, query, mode, provider, model, answer,
                       followups_json, metrics_json, report_filename, created_at
                FROM turns
                WHERE thread_id = ?
                ORDER BY created_at ASC
                """,
                (thread_id,),
            ).fetchall()

            turns: list[dict[str, Any]] = []
            for tr in turn_rows:
                src_rows = conn.execute(
                    """
                    SELECT idx, title, url, domain, snippet, excerpt,
                           author, published_date, provider
                    FROM sources
                    WHERE turn_id = ?
                    ORDER BY idx ASC
                    """,
                    (tr["id"],),
                ).fetchall()
                turns.append(
                    {
                        "id": tr["id"],
                        "thread_id": tr["thread_id"],
                        "query": tr["query"],
                        "mode": tr["mode"],
                        "provider": tr["provider"],
                        "model": tr["model"],
                        "answer": tr["answer"],
                        "followups": json.loads(tr["followups_json"] or "[]"),
                        "metrics": json.loads(tr["metrics_json"] or "{}"),
                        "report_filename": tr["report_filename"],
                        "created_at": tr["created_at"],
                        "sources": [dict(s) for s in src_rows],
                    }
                )

            thread = dict(row)
            thread["turns"] = turns
            return thread

    def delete_thread(self, thread_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM threads WHERE id = ?", (thread_id,))
            return cur.rowcount > 0

    def add_turn(
        self,
        *,
        thread_id: str,
        query: str,
        mode: str,
        provider: str,
        model: str,
        answer: str,
        sources: list[SourceDocument],
        followups: list[str] | None = None,
        metrics: dict[str, Any] | None = None,
        report_filename: str | None = None,
    ) -> dict[str, Any]:
        turn_id = uuid.uuid4().hex[:12]
        now = _now_iso()
        followups_list = followups or []
        metrics_dict = metrics or {}

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO turns (
                    id, thread_id, query, mode, provider, model, answer,
                    followups_json, metrics_json, report_filename, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    turn_id,
                    thread_id,
                    query,
                    mode,
                    provider,
                    model,
                    answer,
                    json.dumps(followups_list),
                    json.dumps(metrics_dict),
                    report_filename,
                    now,
                ),
            )
            for src in sources:
                conn.execute(
                    """
                    INSERT INTO sources (
                        turn_id, idx, title, url, domain, snippet, excerpt,
                        author, published_date, provider
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        turn_id,
                        src.idx,
                        src.title,
                        src.url,
                        src.domain,
                        src.snippet,
                        src.excerpt,
                        src.author,
                        src.published_date,
                        src.provider,
                    ),
                )
            conn.execute(
                "UPDATE threads SET updated_at = ? WHERE id = ?",
                (now, thread_id),
            )

        return {
            "id": turn_id,
            "thread_id": thread_id,
            "query": query,
            "mode": mode,
            "provider": provider,
            "model": model,
            "answer": answer,
            "sources": [s.to_dict() for s in sources],
            "followups": followups_list,
            "metrics": metrics_dict,
            "report_filename": report_filename,
            "created_at": now,
        }

    def export_markdown(self, thread_id: str) -> str | None:
        thread = self.get_thread(thread_id)
        if not thread:
            return None

        lines = [
            f"# {thread['title']}",
            "",
            f"*Exported on {datetime.now(UTC).strftime('%Y-%m-%d')}*",
            "",
        ]

        all_sources: list[dict[str, Any]] = []
        seen_urls: set[str] = set()

        for turn in thread["turns"]:
            lines.append(f"## {turn['query']}")
            lines.append("")
            lines.append(turn["answer"].strip())
            lines.append("")
            for src in turn["sources"]:
                url = src.get("url", "")
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    all_sources.append(src)

        if all_sources:
            lines.append("## References")
            lines.append("")
            for i, src in enumerate(all_sources, start=1):
                lines.append(f"{i}. {_format_apa_reference(src)}")
            lines.append("")

        return "\n".join(lines)
