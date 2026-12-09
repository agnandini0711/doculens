"""
app.py — 4-Tab Streamlit Dashboard for DocuLens.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.db import (
    DEFAULT_DB_PATH,
    PROJECT_ROOT,
    get_connection,
    init_db,
    run_readonly_sql,
    update_feedback,
)
from src.evals import DEFAULT_RESULTS_PATH, run_benchmark
from src.ingest import ingest_directory, ingest_pdf
from src.qa import answer_question
from src.search import HybridSearchEngine

load_dotenv(PROJECT_ROOT / ".env", override=True)

# On Streamlit Community Cloud, bridge st.secrets into environment variables if present
try:
    for _key in ("GEMINI_API_KEY", "OPENAI_API_KEY", "WEBHOOK_URL"):
        if _key in st.secrets and not os.getenv(_key):
            os.environ[_key] = str(st.secrets[_key])
except Exception:
    pass

SAMPLE_DIR = PROJECT_ROOT / "data" / "sample_docs"
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"

st.set_page_config(page_title="DocuLens — Enterprise Document Intelligence", layout="wide")


@st.cache_resource
def load_engine() -> HybridSearchEngine:
    init_db(DEFAULT_DB_PATH)
    conn = get_connection(DEFAULT_DB_PATH)
    count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    conn.close()
    if count == 0 and SAMPLE_DIR.exists():
        ingest_directory(SAMPLE_DIR, db_path=DEFAULT_DB_PATH)
    return HybridSearchEngine(db_path=DEFAULT_DB_PATH)


engine = load_engine()

# Header
st.title("DocuLens — Enterprise Document Intelligence & AI Evals")
st.caption(
    f"OCR + Table Validation + Hybrid Search (BM25 + {engine.embedding_backend}) + Cited Q&A + SQL Analytics"
)

tab_ask, tab_upload, tab_evals, tab_obs = st.tabs(
    ["1. Ask Documents", "2. Upload & Alerts", "3. AI Evals Benchmark", "4. SQL Observability & Webhooks"]
)

# ==============================================================================
# TAB 1: ASK DOCUMENTS (Hybrid RAG + SQL Router)
# ==============================================================================
with tab_ask:
    col_left, col_right = st.columns([3, 1])
    with col_right:
        search_mode = st.radio("Retrieval Mode", ["hybrid", "semantic", "bm25"], index=0)
        doc_filter = st.selectbox("Filter Document Type", ["All", "Contract", "Invoice", "Financial Report"])
        all_files = ["All"] + [
            r["filename"] for r in run_readonly_sql("SELECT filename FROM documents ORDER BY filename", DEFAULT_DB_PATH)
        ]
        file_filter = st.selectbox("Filter Specific PDF", all_files)
        enable_sql = st.checkbox("Auto-route numeric questions to SQL", value=True)

    with col_left:
        st.markdown("**Try a sample question:**")
        samples = [
            "How far in advance must we send a letter to cancel our cloud hosting contract early?",
            "Which department had the lowest capital utilisation?",
            "What is the total amount across all invoices?",
            "Which contracts expire soonest?",
            "How fast must unauthorized break-ins be reported to leadership?",
        ]
        sample_cols = st.columns(len(samples))
        for idx, sq in enumerate(samples):
            if sample_cols[idx].button(f"Sample {idx + 1}", help=sq, width="stretch"):
                st.session_state["question_input"] = sq

        question = st.text_input(
            "Ask a question across your enterprise documents:",
            value=st.session_state.get("question_input", ""),
            placeholder="e.g., What are the payment terms with Acme Cloud Systems?",
        )

        if st.button("Ask DocuLens", type="primary") and question.strip():
            result = answer_question(
                question=question.strip(),
                engine=engine,
                mode=search_mode,
                doc_type=None if doc_filter == "All" else doc_filter,
                filename=None if file_filter == "All" else file_filter,
                enable_sql_routing=enable_sql,
                log_to_db=True,
                db_path=DEFAULT_DB_PATH,
            )
            st.session_state["last_result"] = result

        if "last_result" in st.session_state:
            res = st.session_state["last_result"]
            synth = res.get("synthesizer", "Extractive")
            short_synth = "Gemini" if "Gemini" in synth else ("OpenAI" if "OpenAI" in synth else ("SQL" if "SQL" in synth else "Offline"))
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Route", f"{res['route']} · {short_synth}")
            m2.metric("Mode", res["search_mode"].upper())
            m3.metric("Faithfulness", f"{res['faithfulness']:.2f}")
            m4.metric("Latency", f"{res['latency_ms']:.1f} ms")

            st.success(res["answer"])

            if res.get("sql_used"):
                with st.expander("Executed SQL Query", expanded=True):
                    st.code(res["sql_used"], language="sql")

            if res.get("retrieved_chunks"):
                with st.expander("Top Retrieved Passages & Page Citations"):
                    for c in res["retrieved_chunks"]:
                        st.markdown(
                            f"**[{c['filename']}, p. {c['page_number']}]** "
                            f"*(type: {c['doc_type']}, score: {c['score']})*"
                        )
                        st.write(c["text"])
                        st.divider()

            # User feedback buttons for AI Observability
            if res.get("log_id"):
                fb_c1, fb_c2, _ = st.columns([1, 1, 6])
                if fb_c1.button("Helpful 👍"):
                    update_feedback(res["log_id"], 1, DEFAULT_DB_PATH)
                    st.toast("Saved positive feedback!")
                if fb_c2.button("Incorrect 👎"):
                    update_feedback(res["log_id"], -1, DEFAULT_DB_PATH)
                    st.toast("Logged failure for observability review!")

# ==============================================================================
# TAB 2: UPLOAD PDF & AUTOMATED WORKFLOW ALERTS
# ==============================================================================
with tab_upload:
    st.subheader("Upload a New PDF (Native or Scanned)")
    uploaded = st.file_uploader("Drop a Contract, Invoice, or Financial Report PDF", type=["pdf"])
    if uploaded is not None and st.button("Ingest & Validate PDF", type="primary"):
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        dest = UPLOAD_DIR / Path(uploaded.name).name
        dest.write_bytes(uploaded.read())
        with st.spinner("Extracting text/tables (running Tesseract OCR if scanned)..."):
            summary = ingest_pdf(dest, db_path=DEFAULT_DB_PATH)
            engine.rebuild_index()
        st.session_state["last_upload_summary"] = summary
        st.rerun()

    if "last_upload_summary" in st.session_state:
        summary = st.session_state["last_upload_summary"]
        st.success(f"Ingested `{summary['filename']}` as **{summary['doc_type']}** ({summary['chunks']} chunks).")
        for al in summary["alerts"]:
            st.warning(f"**[{al['severity']}] {al['alert_type']}**: {al['message']}")

    st.subheader("Automated Workflow Alerts")
    alerts = run_readonly_sql(
        "SELECT severity, alert_type, filename, message, created_at FROM alerts ORDER BY severity ASC, id DESC",
        DEFAULT_DB_PATH,
    )
    if alerts:
        st.dataframe(pd.DataFrame(alerts), width="stretch", hide_index=True)
    else:
        st.info("No active workflow alerts.")

    st.subheader("Document Inventory (Extracted Metadata & Math Validation)")
    docs = run_readonly_sql(
        """
        SELECT filename, doc_type, organization, doc_date, expiry_date,
               stated_total, computed_sum,
               CASE math_valid WHEN 1 THEN 'PASS' WHEN 0 THEN 'MISMATCH' ELSE 'N/A' END AS math_check,
               CASE used_ocr WHEN 1 THEN 'OCR (Tesseract)' ELSE 'Native PDF' END AS extraction,
               page_count
        FROM documents ORDER BY id ASC
        """,
        DEFAULT_DB_PATH,
    )
    st.dataframe(pd.DataFrame(docs), width="stretch", hide_index=True)

    with st.expander("View Extracted Table Line Items (Stored in SQLite)"):
        items = run_readonly_sql(
            "SELECT filename, doc_type, item_name, budget_amount, amount, utilisation_pct FROM line_items",
            DEFAULT_DB_PATH,
        )
        if items:
            st.dataframe(pd.DataFrame(items), width="stretch", hide_index=True)

# ==============================================================================
# TAB 3: AI EVALS BENCHMARK
# ==============================================================================
with tab_evals:
    st.subheader("40-Question Retrieval & Groundedness Benchmark")
    if st.button("Run / Refresh 40-Question Benchmark", type="primary"):
        with st.spinner("Benchmarking BM25 vs. Semantic Embeddings vs. Hybrid RRF..."):
            eval_data = run_benchmark(engine=engine, db_path=DEFAULT_DB_PATH)
            st.session_state["eval_data"] = eval_data
    elif "eval_data" not in st.session_state and DEFAULT_RESULTS_PATH.exists():
        st.session_state["eval_data"] = json.loads(DEFAULT_RESULTS_PATH.read_text(encoding="utf-8"))

    if "eval_data" in st.session_state:
        ev = st.session_state["eval_data"]
        df_sum = pd.DataFrame(ev["summary"])
        st.dataframe(df_sum, width="stretch", hide_index=True)

        # Grouped side-by-side bar chart comparing retrieval & accuracy metrics
        chart_df = df_sum.set_index("mode")[["recall_at_3", "recall_at_5", "mrr", "citation_accuracy", "answer_accuracy"]]
        st.bar_chart(chart_df, stack=False)

        # Paired Bootstrap Statistical Significance Test
        st.subheader("Statistical Significance (Paired Bootstrap, 2,000 Resamples)")
        sig = ev["significance_tests"]["hybrid_vs_bm25_mrr"]
        sig_r5 = ev["significance_tests"]["hybrid_vs_bm25_recall5"]
        c1, c2 = st.columns(2)
        c1.info(
            f"**Hybrid vs. BM25 (MRR):** Δ = `+{sig['delta']:.4f}`  |  "
            f"95% CI: `[{sig['ci_95_low']:.4f}, {sig['ci_95_high']:.4f}]`  |  "
            f"**p-value = `{sig['p_value']:.4f}`**"
        )
        c2.info(
            f"**Hybrid vs. BM25 (Recall@5):** Δ = `+{sig_r5['delta']:.4f}`  |  "
            f"95% CI: `[{sig_r5['ci_95_low']:.4f}, {sig_r5['ci_95_high']:.4f}]`  |  "
            f"**p-value = `{sig_r5['p_value']:.4f}`**"
        )

        # Category breakdown
        st.subheader("Breakdown by Query Category (MRR)")
        cat_rows = []
        for mode, cats in ev["category_breakdown"].items():
            row = {"mode": mode}
            for cat_name, vals in cats.items():
                row[f"{cat_name}_mrr"] = vals["mrr"]
                row[f"{cat_name}_recall5"] = vals["recall_at_5"]
            cat_rows.append(row)
        st.dataframe(pd.DataFrame(cat_rows), width="stretch", hide_index=True)

        with st.expander("Inspect Hybrid Error / Failure Cases"):
            if ev["hybrid_failures"]:
                st.dataframe(pd.DataFrame(ev["hybrid_failures"]), width="stretch", hide_index=True)
            else:
                st.success("Zero retrieval or keyword failures on Hybrid RRF!")
    else:
        st.info("Click **Run / Refresh 40-Question Benchmark** above to compute live metrics.")

# ==============================================================================
# TAB 4: SQL OBSERVABILITY & WEBHOOKS
# ==============================================================================
with tab_obs:
    st.subheader("AI Observability Metrics")
    logs = run_readonly_sql("SELECT * FROM query_logs ORDER BY id DESC LIMIT 100", DEFAULT_DB_PATH)
    if logs:
        df_logs = pd.DataFrame(logs)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Queries Logged", len(df_logs))
        k2.metric("Avg Latency", f"{df_logs['latency_ms'].mean():.1f} ms")
        k3.metric("Avg Faithfulness", f"{df_logs['faithfulness'].dropna().mean():.2f}")
        rated = df_logs["feedback"].dropna()
        pos_rate = f"{(rated == 1).mean() * 100:.0f}%" if len(rated) else "N/A"
        k4.metric("Thumbs-Up Rate", pos_rate)

        st.dataframe(
            df_logs[["id", "question", "route", "search_mode", "faithfulness", "latency_ms", "feedback", "created_at"]],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Ask a few questions in Tab 1 to populate live query logs.")

    st.subheader("Fired Workflow Webhook Events")
    hooks = run_readonly_sql("SELECT * FROM webhook_events ORDER BY id DESC LIMIT 30", DEFAULT_DB_PATH)
    if hooks:
        st.dataframe(pd.DataFrame(hooks), width="stretch", hide_index=True)

    st.subheader("Interactive Read-Only SQL Explorer")
    default_sql = (
        "SELECT item_name AS department, budget_amount, amount AS actual_spend, utilisation_pct\n"
        "FROM line_items WHERE utilisation_pct IS NOT NULL ORDER BY utilisation_pct ASC;"
    )
    sql_input = st.text_area("Run any SELECT query over documents, line_items, alerts, or query_logs:", default_sql)
    if st.button("Execute SQL"):
        try:
            res_rows = run_readonly_sql(sql_input, DEFAULT_DB_PATH)
            st.dataframe(pd.DataFrame(res_rows), width="stretch", hide_index=True)
        except Exception as exc:
            st.error(f"SQL Error: {exc}")
