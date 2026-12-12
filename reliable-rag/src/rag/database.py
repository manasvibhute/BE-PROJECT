import json
import sqlite3
from pathlib import Path
from typing import Any


def _connect(database_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection and ensure foreign-key behavior."""

    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db(database_path: str | Path) -> None:
    """Create the database tables if they do not exist."""

    with _connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_name TEXT NOT NULL,
                file_hash TEXT NOT NULL UNIQUE,
                page_count INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                status TEXT NOT NULL,
                uploaded_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS query_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                model_name TEXT NOT NULL,
                top_k INTEGER NOT NULL,
                latency_seconds REAL NOT NULL,
                sources_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


def add_document(
    database_path: str | Path,
    doc_name: str,
    file_hash: str,
    page_count: int,
    chunk_count: int,
    status: str,
) -> dict[str, Any] | None:
    """Add a document and return it, or None when the hash already exists."""

    with _connect(database_path) as connection:
        cursor = connection.execute(
            """
            INSERT OR IGNORE INTO documents
            (doc_name, file_hash, page_count, chunk_count, status, uploaded_at)
            VALUES (?, ?, ?, ?, ?, datetime('now'))
            """,
            (doc_name, file_hash, page_count, chunk_count, status),
        )
        if cursor.rowcount == 0:
            return None
        row = connection.execute(
            "SELECT * FROM documents WHERE id = ?",
            (cursor.lastrowid,),
        ).fetchone()
        return dict(row) if row is not None else None


def get_document_by_hash(
    database_path: str | Path,
    file_hash: str,
) -> dict[str, Any] | None:
    """Find a document by SHA-256 hash."""

    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT * FROM documents WHERE file_hash = ?",
            (file_hash,),
        ).fetchone()
        return dict(row) if row is not None else None


def list_documents(database_path: str | Path) -> list[dict[str, Any]]:
    """List documents ordered by newest upload."""

    with _connect(database_path) as connection:
        rows = connection.execute(
            "SELECT * FROM documents ORDER BY id DESC"
        ).fetchall()
        return [dict(row) for row in rows]


def delete_document(database_path: str | Path, document_id: int) -> dict[str, Any] | None:
    """Delete a document record and return the deleted row."""

    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT * FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        if row is None:
            return None
        connection.execute(
            "DELETE FROM documents WHERE id = ?",
            (document_id,),
        )
        return dict(row)


def log_query(
    database_path: str | Path,
    question: str,
    answer: str,
    model_name: str,
    top_k: int,
    latency_seconds: float,
    sources: list[dict[str, Any]],
) -> dict[str, Any]:
    """Log one query and its source metadata."""

    sources_json = json.dumps(sources, ensure_ascii=False)
    with _connect(database_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO query_logs
            (question, answer, model_name, top_k, latency_seconds, sources_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
            """,
            (
                question,
                answer,
                model_name,
                top_k,
                latency_seconds,
                sources_json,
            ),
        )
        row = connection.execute(
            "SELECT * FROM query_logs WHERE id = ?",
            (cursor.lastrowid,),
        ).fetchone()
        return dict(row)


def list_query_logs(database_path: str | Path) -> list[dict[str, Any]]:
    """List query logs in newest-first order."""

    with _connect(database_path) as connection:
        rows = connection.execute(
            "SELECT * FROM query_logs ORDER BY id DESC"
        ).fetchall()
        results = [dict(row) for row in rows]
        for result in results:
            result["sources"] = json.loads(result.pop("sources_json"))
        return results
