"""
test_pipeline.py — End-to-end tests verifying OCR, validation alerts,
hybrid search, SQL Q&A routing, AI evals, and FastAPI endpoints.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api import app
from src.db import init_db, run_readonly_sql
from src.evals import run_benchmark
from src.ingest import ingest_directory
from src.qa import answer_question
from src.search import HybridSearchEngine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample_docs"


def test_ingestion_ocr_and_alerts(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)

    summaries = ingest_directory(SAMPLE_DIR, db_path=db_path)
    assert len(summaries) == 8

    # Confirm 2 scanned PDFs triggered real Tesseract OCR
    ocr_docs = [s["filename"] for s in summaries if s["used_ocr"]]
    assert "contract_orion_security_scanned.pdf" in ocr_docs
    assert "invoice_zenith_2026_311_scanned.pdf" in ocr_docs

    # Confirm all 3 automated alert types fired
    alerts = run_readonly_sql("SELECT alert_type, filename FROM alerts", db_path)
    alert_types = {a["alert_type"] for a in alerts}
    assert "MATH_MISMATCH" in alert_types
    assert "CONTRACT_EXPIRING" in alert_types
    assert "MISSING_FIELD" in alert_types

    # Confirm webhook audit logs were recorded for alerts
    webhooks = run_readonly_sql("SELECT * FROM webhook_events", db_path)
    assert len(webhooks) >= 3


def test_hybrid_search_sql_qa_and_evals(tmp_path: Path):
    db_path = tmp_path / "test_qa.db"
    init_db(db_path)
    ingest_directory(SAMPLE_DIR, db_path=db_path)

    engine = HybridSearchEngine(db_path=db_path)
    assert len(engine.chunks) > 10

    # 1. SQL-routed numeric question
    sql_res = answer_question(
        "Which department had the lowest capital utilisation?",
        engine=engine,
        db_path=db_path,
    )
    assert sql_res["route"] == "SQL"
    assert "Rural Transport" in sql_res["answer"]
    assert "57.0%" in sql_res["answer"]

    # 2. Semantic RAG question over scanned OCR contract
    rag_res = answer_question(
        "How fast must unauthorized break-ins be reported to leadership?",
        engine=engine,
        mode="hybrid",
        db_path=db_path,
    )
    assert rag_res["route"] == "RAG"
    assert "2 hours" in rag_res["answer"]
    assert rag_res["faithfulness"] > 0.5

    # 3. Benchmark harness runs cleanly across all 40 questions
    bench = run_benchmark(engine=engine, db_path=db_path, save_path=None)
    by_mode = {row["mode"]: row for row in bench["summary"]}
    assert by_mode["hybrid"]["recall_at_5"] >= 0.85
    assert by_mode["hybrid"]["mrr"] >= by_mode["bm25"]["mrr"]


def test_fastapi_endpoints():
    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_docs = client.get("/documents")
    assert r_docs.status_code == 200
    assert len(r_docs.json()) >= 8

    r_ask = client.post(
        "/ask",
        json={"question": "What is the total amount across all invoices?", "mode": "hybrid"},
    )
    assert r_ask.status_code == 200
    assert r_ask.json()["route"] == "SQL"

    r_hook = client.post("/webhook/receiver", json={"event_type": "TEST_PING", "ok": True})
    assert r_hook.status_code == 200
