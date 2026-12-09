"""
db.py — SQLite storage layer for DocuLens.

Tables:
  1. documents        : Metadata & auto-classified type for each ingested PDF.
  2. chunks           : Text chunks with exact (filename, page_number) for citations.
  3. line_items       : Extracted table rows (e.g. invoice items, department budgets) for SQL Q&A.
  4. alerts           : Automated workflow alerts (math mismatch, expiring contract, missing field).
  5. query_logs       : AI Observability log (latency, search mode, faithfulness, user feedback).
  6. webhook_events   : Local log of fired webhook JSON payloads for live demos.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "doculens.db"


def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with dictionary-like Row access."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create all tables if they do not already exist."""
    conn = get_connection(db_path)
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS documents (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            filename        TEXT UNIQUE NOT NULL,
            doc_type        TEXT NOT NULL,          -- Contract | Invoice | Financial Report
            organization    TEXT,
            doc_date        TEXT,                   -- YYYY-MM-DD (if found)
            expiry_date     TEXT,                   -- YYYY-MM-DD (contracts)
            stated_total    REAL,                   -- Main contract/invoice/report total
            computed_sum    REAL,                   -- Sum of extracted line items
            math_valid      INTEGER,                -- 1 = valid, 0 = mismatch, NULL = n/a
            page_count      INTEGER NOT NULL,
            used_ocr        INTEGER NOT NULL DEFAULT 0,
            ingested_at     TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS chunks (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id          INTEGER NOT NULL,
            filename        TEXT NOT NULL,
            doc_type        TEXT NOT NULL,
            page_number     INTEGER NOT NULL,
            chunk_index     INTEGER NOT NULL,
            text            TEXT NOT NULL,
            FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS line_items (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id          INTEGER NOT NULL,
            filename        TEXT NOT NULL,
            doc_type        TEXT NOT NULL,
            item_name       TEXT NOT NULL,
            budget_amount   REAL,                   -- Used by Financial Reports
            amount          REAL NOT NULL,          -- Invoice line amount or actual spend
            utilisation_pct REAL,                   -- Used by Financial Reports
            FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS alerts (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            filename        TEXT NOT NULL,
            alert_type      TEXT NOT NULL,          -- MATH_MISMATCH | CONTRACT_EXPIRING | MISSING_FIELD
            severity        TEXT NOT NULL,          -- HIGH | MEDIUM
            message         TEXT NOT NULL,
            created_at      TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS query_logs (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            question        TEXT NOT NULL,
            route           TEXT NOT NULL,          -- RAG | SQL
            search_mode     TEXT NOT NULL,          -- bm25 | semantic | hybrid | sql
            answer          TEXT NOT NULL,
            citations_json  TEXT NOT NULL,
            faithfulness    REAL,
            latency_ms      REAL NOT NULL,
            feedback        INTEGER,                -- 1 = thumbs up, -1 = thumbs down, NULL = none
            created_at      TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS webhook_events (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            event_type      TEXT NOT NULL,
            payload_json    TEXT NOT NULL,
            status_code     INTEGER,
            created_at      TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def clear_document(filename: str, db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Remove an existing document and its child records before re-ingesting."""
    conn = get_connection(db_path)
    cur = conn.cursor()
    row = cur.execute("SELECT id FROM documents WHERE filename = ?", (filename,)).fetchone()
    if row:
        doc_id = row["id"]
        cur.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        cur.execute("DELETE FROM line_items WHERE doc_id = ?", (doc_id,))
        cur.execute("DELETE FROM alerts WHERE filename = ?", (filename,))
        cur.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    conn.commit()
    conn.close()


def log_query(
    question: str,
    route: str,
    search_mode: str,
    answer: str,
    citations: list[dict[str, Any]],
    faithfulness: float | None,
    latency_ms: float,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Record every user query for AI Observability & failure analysis."""
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO query_logs
            (question, route, search_mode, answer, citations_json, faithfulness, latency_ms, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            question,
            route,
            search_mode,
            answer,
            json.dumps(citations),
            faithfulness,
            round(latency_ms, 2),
            utc_now(),
        ),
    )
    log_id = cur.lastrowid
    conn.commit()
    conn.close()
    return int(log_id)


def update_feedback(log_id: int, feedback: int, db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Save thumbs-up (+1) or thumbs-down (-1) feedback for a logged query."""
    conn = get_connection(db_path)
    conn.execute("UPDATE query_logs SET feedback = ? WHERE id = ?", (feedback, log_id))
    conn.commit()
    conn.close()


def log_webhook_event(
    event_type: str,
    payload: dict[str, Any],
    status_code: int = 200,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Persist fired webhook payloads so they can be inspected in the dashboard."""
    conn = get_connection(db_path)
    conn.execute(
        """
        INSERT INTO webhook_events (event_type, payload_json, status_code, created_at)
        VALUES (?, ?, ?, ?)
        """,
        (event_type, json.dumps(payload), status_code, utc_now()),
    )
    conn.commit()
    conn.close()


def run_readonly_sql(query: str, db_path: Path | str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Safely execute a read-only SELECT query and return rows as dicts."""
    cleaned = query.strip().lstrip("(")
    if not cleaned.upper().startswith("SELECT"):
        raise ValueError("Only read-only SELECT queries are permitted.")
    forbidden = ("INSERT ", "UPDATE ", "DELETE ", "DROP ", "ALTER ", "ATTACH ", "PRAGMA ")
    upper_q = query.upper()
    if any(word in upper_q for word in forbidden):
        raise ValueError("Mutating SQL statements are not permitted.")

    conn = get_connection(db_path)
    rows = conn.execute(query).fetchall()
    conn.close()
    return [dict(r) for r in rows]
