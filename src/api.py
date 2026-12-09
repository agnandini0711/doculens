"""
api.py — Clean FastAPI Backend for DocuLens.

Endpoints:
  GET  /health            : Service status & index stats
  GET  /documents         : List ingested PDFs + extracted metadata + validation flags
  POST /upload            : Upload a PDF -> OCR/parse -> validate -> re-index
  POST /ask               : Hybrid RAG / SQL Q&A with exact page citations
  POST /feedback          : Record thumbs-up (+1) / thumbs-down (-1) on a query
  GET  /alerts            : List automated workflow alerts
  GET  /evals             : Return cached evaluation benchmark results
  POST /evals/run         : Re-run the 40-question evaluation benchmark live
  GET  /logs              : AI Observability query logs
  GET  /webhooks          : Audit log of fired webhook payloads
  POST /webhook/receiver  : Local webhook sink for testing workflow integrations
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.db import (
    DEFAULT_DB_PATH,
    PROJECT_ROOT,
    get_connection,
    init_db,
    log_webhook_event,
    run_readonly_sql,
    update_feedback,
)
from src.evals import DEFAULT_RESULTS_PATH, run_benchmark
from src.ingest import ingest_directory, ingest_pdf
from src.qa import answer_question
from src.search import HybridSearchEngine

load_dotenv(PROJECT_ROOT / ".env")

UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample_docs"

app = FastAPI(
    title="DocuLens — Enterprise Document Intelligence API",
    description="OCR, Hybrid Search (BM25 + Embeddings), Cited Q&A, SQL Analytics, Automated Alerts & AI Evals.",
    version="1.0.0",
)

_engine: HybridSearchEngine | None = None


def get_engine() -> HybridSearchEngine:
    """Lazy-initialize SQLite, bootstrap sample docs if empty, and return the search engine."""
    global _engine
    init_db(DEFAULT_DB_PATH)
    conn = get_connection(DEFAULT_DB_PATH)
    doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    conn.close()

    if doc_count == 0 and SAMPLE_DIR.exists():
        ingest_directory(SAMPLE_DIR, db_path=DEFAULT_DB_PATH)

    if _engine is None:
        _engine = HybridSearchEngine(db_path=DEFAULT_DB_PATH)
    return _engine


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)
    mode: str = Field(default="hybrid", pattern="^(bm25|semantic|hybrid)$")
    top_k: int = Field(default=5, ge=1, le=10)
    doc_type: str | None = None
    enable_sql_routing: bool = True


class FeedbackRequest(BaseModel):
    log_id: int
    feedback: int = Field(..., ge=-1, le=1)


@app.get("/health")
def health() -> dict[str, Any]:
    engine = get_engine()
    return {
        "status": "ok",
        "chunks_indexed": len(engine.chunks),
        "embedding_backend": engine.embedding_backend,
    }


@app.get("/documents")
def list_documents() -> list[dict[str, Any]]:
    get_engine()
    return run_readonly_sql("SELECT * FROM documents ORDER BY id ASC", DEFAULT_DB_PATH)


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename).name
    dest = UPLOAD_DIR / safe_name
    dest.write_bytes(await file.read())

    summary = ingest_pdf(dest, db_path=DEFAULT_DB_PATH)
    engine = get_engine()
    engine.rebuild_index()
    return summary


@app.post("/ask")
def ask(req: AskRequest) -> dict[str, Any]:
    engine = get_engine()
    return answer_question(
        question=req.question,
        engine=engine,
        mode=req.mode,
        top_k=req.top_k,
        doc_type=req.doc_type,
        enable_sql_routing=req.enable_sql_routing,
        log_to_db=True,
        db_path=DEFAULT_DB_PATH,
    )


@app.post("/feedback")
def submit_feedback(req: FeedbackRequest) -> dict[str, str]:
    update_feedback(req.log_id, req.feedback, db_path=DEFAULT_DB_PATH)
    return {"status": "saved"}


@app.get("/alerts")
def list_alerts() -> list[dict[str, Any]]:
    get_engine()
    return run_readonly_sql("SELECT * FROM alerts ORDER BY id DESC", DEFAULT_DB_PATH)


@app.get("/logs")
def list_logs() -> list[dict[str, Any]]:
    get_engine()
    return run_readonly_sql("SELECT * FROM query_logs ORDER BY id DESC LIMIT 100", DEFAULT_DB_PATH)


@app.get("/webhooks")
def list_webhooks() -> list[dict[str, Any]]:
    get_engine()
    return run_readonly_sql("SELECT * FROM webhook_events ORDER BY id DESC LIMIT 50", DEFAULT_DB_PATH)


@app.post("/webhook/receiver")
def receive_webhook(payload: dict[str, Any]) -> dict[str, str]:
    """Local webhook endpoint to demonstrate live HTTP workflow integrations."""
    log_webhook_event(
        event_type=str(payload.get("event_type", "EXTERNAL_WEBHOOK")),
        payload=payload,
        status_code=200,
        db_path=DEFAULT_DB_PATH,
    )
    return {"status": "received"}


@app.get("/evals")
def get_evals() -> dict[str, Any]:
    if DEFAULT_RESULTS_PATH.exists():
        return json.loads(DEFAULT_RESULTS_PATH.read_text(encoding="utf-8"))
    engine = get_engine()
    return run_benchmark(engine=engine, db_path=DEFAULT_DB_PATH)


@app.post("/evals/run")
def run_evals() -> dict[str, Any]:
    engine = get_engine()
    return run_benchmark(engine=engine, db_path=DEFAULT_DB_PATH)
