"""
qa.py — Cited RAG Q&A + SQL Numeric Router + Faithfulness Scoring + Observability Logging.

How every question is handled:
  1. Check if the question is a structured/aggregate numeric query (e.g., total invoice spend,
     lowest departmental utilisation, expiring contracts, detected alerts).
     If yes -> route directly to SQLite SQL for 100% exact calculations.
  2. Otherwise -> retrieve top chunks via HybridSearchEngine (BM25 / Semantic / Hybrid)
     and synthesize a citation-grounded answer:
       - Uses Gemini or OpenAI API if configured in .env
       - Falls back to a transparent extractive synthesizer (works 100% offline!)
  3. Compute a groundedness/faithfulness score and log everything to `query_logs`.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

import httpx

from src.db import DEFAULT_DB_PATH, log_query, run_readonly_sql
from src.ingest import fire_webhook
from src.search import HybridSearchEngine, tokenize

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "and", "or",
    "in", "on", "for", "with", "by", "at", "from", "as", "that", "this", "it",
    "what", "which", "who", "how", "when", "where", "does", "did", "do", "must",
    "can", "will", "should", "our", "we", "all", "any", "has", "have", "had",
}


def route_to_sql(question: str, db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    """
    Route structured numeric / aggregation questions directly to SQLite.
    Returns None if the question should be handled by document RAG instead.
    """
    q = question.lower().strip()

    # 1. Lowest / highest departmental capital utilisation
    if "utilisation" in q or "utilization" in q:
        if "lowest" in q or "worst" in q or "least" in q:
            sql = (
                "SELECT filename, item_name AS department, budget_amount, amount AS actual_spend, "
                "utilisation_pct FROM line_items WHERE utilisation_pct IS NOT NULL "
                "ORDER BY utilisation_pct ASC LIMIT 1"
            )
            rows = run_readonly_sql(sql, db_path)
            if rows:
                r = rows[0]
                return {
                    "sql": sql,
                    "answer": (
                        f"**{r['department']}** had the lowest capital utilisation at "
                        f"**{r['utilisation_pct']:.1f}%** (Actual Spend: ${r['actual_spend']:,.0f} out of "
                        f"${r['budget_amount']:,.0f} budget) [{r['filename']}, p. 2]."
                    ),
                    "citations": [{"filename": r["filename"], "page_number": 2, "score": 1.0}],
                }
        if "highest" in q or "best" in q or "most" in q:
            sql = (
                "SELECT filename, item_name AS department, budget_amount, amount AS actual_spend, "
                "utilisation_pct FROM line_items WHERE utilisation_pct IS NOT NULL "
                "ORDER BY utilisation_pct DESC LIMIT 1"
            )
            rows = run_readonly_sql(sql, db_path)
            if rows:
                r = rows[0]
                return {
                    "sql": sql,
                    "answer": (
                        f"**{r['department']}** achieved the highest capital utilisation at "
                        f"**{r['utilisation_pct']:.1f}%** (Actual Spend: ${r['actual_spend']:,.0f} out of "
                        f"${r['budget_amount']:,.0f} budget) [{r['filename']}, p. 2]."
                    ),
                    "citations": [{"filename": r["filename"], "page_number": 2, "score": 1.0}],
                }

    # 2. Total invoice value across all invoices
    if ("total" in q or "sum" in q) and "invoices" in q:
        sql = (
            "SELECT COUNT(*) AS invoice_count, SUM(stated_total) AS stated_sum, "
            "SUM(computed_sum) AS verified_line_sum FROM documents WHERE doc_type = 'Invoice'"
        )
        rows = run_readonly_sql(sql, db_path)
        if rows and rows[0]["invoice_count"]:
            r = rows[0]
            return {
                "sql": sql,
                "answer": (
                    f"Across **{r['invoice_count']} invoices**, stated totals sum to "
                    f"**${r['stated_sum']:,.2f}**, while verified extracted line items sum to "
                    f"**${r['verified_line_sum']:,.2f}** (a ${abs(r['stated_sum'] - r['verified_line_sum']):,.2f} discrepancy)."
                ),
                "citations": [{"filename": "SQLite: documents (Invoice)", "page_number": 1, "score": 1.0}],
            }

    # 3. Contracts expiring soonest / total contract value
    if "contracts" in q and ("expire" in q or "expiring" in q or "soonest" in q):
        sql = (
            "SELECT filename, organization, expiry_date, stated_total FROM documents "
            "WHERE doc_type = 'Contract' AND expiry_date IS NOT NULL ORDER BY expiry_date ASC"
        )
        rows = run_readonly_sql(sql, db_path)
        if rows:
            lines = [
                f"- **{r['organization']}** (`{r['filename']}`): expires **{r['expiry_date']}** (${r['stated_total']:,.0f})"
                for r in rows
            ]
            return {
                "sql": sql,
                "answer": "Contracts ordered by earliest expiry date:\n" + "\n".join(lines),
                "citations": [{"filename": r["filename"], "page_number": 1, "score": 1.0} for r in rows],
            }

    if ("total" in q or "sum" in q) and "contracts" in q:
        sql = "SELECT COUNT(*) AS cnt, SUM(stated_total) AS total_val FROM documents WHERE doc_type = 'Contract'"
        rows = run_readonly_sql(sql, db_path)
        if rows and rows[0]["cnt"]:
            r = rows[0]
            return {
                "sql": sql,
                "answer": f"Across **{r['cnt']} contracts**, the combined contract value is **${r['total_val']:,.2f}**.",
                "citations": [{"filename": "SQLite: documents (Contract)", "page_number": 1, "score": 1.0}],
            }

    # 4. Alerts / math discrepancies summary
    if any(w in q for w in ("alerts", "discrepancies", "mismatches", "flagged")):
        sql = "SELECT filename, alert_type, severity, message FROM alerts ORDER BY severity ASC, id ASC"
        rows = run_readonly_sql(sql, db_path)
        if rows:
            lines = [f"- **[{r['severity']}] {r['alert_type']}** (`{r['filename']}`): {r['message']}" for r in rows]
            return {
                "sql": sql,
                "answer": f"Found **{len(rows)} automated alerts**:\n" + "\n".join(lines),
                "citations": [{"filename": r["filename"], "page_number": 1, "score": 1.0} for r in rows],
            }

    return None


def _call_optional_llm(question: str, chunks: list[dict[str, Any]]) -> tuple[str, str] | None:
    """
    If GEMINI_API_KEY or OPENAI_API_KEY is present in the environment, call the LLM
    with a strict grounding prompt requiring [filename, p. X] citations.
    Returns (answer_text, model_label) or None if unavailable.
    """
    context_blocks = [
        f"[{c['filename']}, p. {c['page_number']}]\n{c['text']}" for c in chunks[:5]
    ]
    context = "\n\n---\n\n".join(context_blocks)
    prompt = (
        "You are a precise enterprise document analyst. Answer the question clearly and concisely "
        "using ONLY the provided excerpts. Always cite sources inline as [filename, p. X]. "
        "When reading financial tables, carefully align numbers with column headers and units "
        "(e.g., 'in thousand' or 'USD'). If the answer is not in the excerpts, say you do not have "
        "enough information.\n\n"
        f"Excerpts:\n{context}\n\nQuestion: {question}\nAnswer:"
    )

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        for model_name in ("gemini-flash-lite-latest", "gemini-3-flash-preview", "gemini-flash-latest"):
            try:
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{model_name}:generateContent?key={gemini_key}"
                )
                resp = httpx.post(
                    url,
                    json={"contents": [{"parts": [{"text": prompt}]}]},
                    timeout=20.0,
                )
                if resp.status_code == 200:
                    text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                    return text, f"Gemini ({model_name})"
            except Exception:
                continue

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_key:
        try:
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {openai_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "temperature": 0.1,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=20.0,
            )
            if resp.status_code == 200:
                text = resp.json()["choices"][0]["message"]["content"].strip()
                return text, "OpenAI (gpt-4o-mini)"
        except Exception:
            pass

    return None


def _extractive_grounded_answer(question: str, chunks: list[dict[str, Any]]) -> str:
    """
    Clean, deterministic offline answer synthesizer:
    Scores individual sentences from the top retrieved chunks against the question
    and returns the 2 most relevant sentences with exact [filename, p. X] citations.
    """
    if not chunks:
        return "I could not find relevant passages in the uploaded documents."

    q_tokens = set(tokenize(question)) - _STOPWORDS
    candidates: list[tuple[float, str, str, int]] = []

    for rank, chunk in enumerate(chunks[:3], start=1):
        # Strip our contextual header prefix before extracting answer sentences
        body = re.sub(r"^[^:]+?\(Page \d+\):\s*", "", chunk["text"])
        raw_sents = re.split(r"(?<=[.!?])\s+|\n+", body)
        for sent in raw_sents:
            sent = sent.strip()
            if len(sent) < 20:
                continue
            s_tokens = set(tokenize(sent)) - _STOPWORDS
            overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
            # Prefer sentences from higher-ranked chunks + strong token overlap
            score = overlap + (0.45 / rank)
            candidates.append((score, sent, chunk["filename"], chunk["page_number"]))

    if not candidates:
        top = chunks[0]
        return f"{top['text'][:350]} [{top['filename']}, p. {top['page_number']}]"

    candidates.sort(key=lambda x: x[0], reverse=True)
    selected: list[str] = []
    seen: set[str] = set()
    for _, sent, fname, page in candidates:
        if sent in seen:
            continue
        seen.add(sent)
        selected.append(f"{sent} [{fname}, p. {page}]")
        if len(selected) >= 2:
            break

    return " ".join(selected)


def compute_faithfulness(answer: str, chunks: list[dict[str, Any]]) -> float:
    """
    Transparent groundedness metric (0.0 to 1.0):
    Measures the fraction of meaningful content words in the answer that appear
    verbatim in the retrieved context chunks.
    """
    if not chunks:
        return 0.0
    # Strip inline citations before checking content grounding
    clean_ans = re.sub(r"\[[^\]]+\]", "", answer)
    ans_tokens = [t for t in tokenize(clean_ans) if t not in _STOPWORDS and len(t) > 2]
    if not ans_tokens:
        return 0.0
    ctx_tokens = set()
    for c in chunks:
        ctx_tokens.update(tokenize(c["text"]))
    supported = sum(1 for t in ans_tokens if t in ctx_tokens)
    return round(supported / len(ans_tokens), 3)


def answer_question(
    question: str,
    engine: HybridSearchEngine,
    mode: str = "hybrid",
    top_k: int = 5,
    doc_type: str | None = None,
    filename: str | None = None,
    enable_sql_routing: bool = True,
    log_to_db: bool = True,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """End-to-end Q&A pipeline with SQL routing, cited RAG, faithfulness check, and logging."""
    t0 = time.perf_counter()

    # Route 1: Exact SQL over structured extracted tables
    if enable_sql_routing:
        sql_res = route_to_sql(question, db_path=db_path)
        if sql_res is not None:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            log_id = None
            if log_to_db:
                log_id = log_query(
                    question=question,
                    route="SQL",
                    search_mode="sql",
                    answer=sql_res["answer"],
                    citations=sql_res["citations"],
                    faithfulness=1.0,
                    latency_ms=latency_ms,
                    db_path=db_path,
                )
            return {
                "log_id": log_id,
                "route": "SQL",
                "search_mode": "sql",
                "synthesizer": "SQLite SQL",
                "sql_used": sql_res["sql"],
                "answer": sql_res["answer"],
                "citations": sql_res["citations"],
                "faithfulness": 1.0,
                "latency_ms": round(latency_ms, 2),
                "retrieved_chunks": [],
            }

    # Route 2: Hybrid Search + Cited RAG
    chunks = engine.search(question, mode=mode, top_k=top_k, doc_type=doc_type, filename=filename)
    llm_out = _call_optional_llm(question, chunks)
    if llm_out:
        answer, synthesizer = llm_out
    else:
        answer, synthesizer = _extractive_grounded_answer(question, chunks), "Offline Extractive"

    citations = [
        {
            "filename": c["filename"],
            "page_number": c["page_number"],
            "doc_type": c["doc_type"],
            "score": c["score"],
        }
        for c in chunks[:3]
    ]
    faithfulness = compute_faithfulness(answer, chunks[:5])
    latency_ms = (time.perf_counter() - t0) * 1000.0

    # Trigger an observability webhook if groundedness is unusually low
    if log_to_db and faithfulness < 0.45:
        fire_webhook(
            event_type="LOW_CONFIDENCE_ANSWER",
            payload={
                "question": question,
                "search_mode": mode,
                "faithfulness": faithfulness,
            },
            db_path=db_path,
        )

    log_id = None
    if log_to_db:
        log_id = log_query(
            question=question,
            route="RAG",
            search_mode=mode,
            answer=answer,
            citations=citations,
            faithfulness=faithfulness,
            latency_ms=latency_ms,
            db_path=db_path,
        )

    return {
        "log_id": log_id,
        "route": "RAG",
        "search_mode": mode,
        "synthesizer": synthesizer,
        "sql_used": None,
        "answer": answer,
        "citations": citations,
        "faithfulness": faithfulness,
        "latency_ms": round(latency_ms, 2),
        "retrieved_chunks": chunks,
    }
