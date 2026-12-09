# DocuLens — Enterprise Document Intelligence & AI Evaluation System

**Live Demo:** [https://doculens-eyvm7b4t6ke7ehjsvgndge.streamlit.app/](https://doculens-eyvm7b4t6ke7ehjsvgndge.streamlit.app/)

An end-to-end, plain-Python **Document Intelligence, Hybrid Search, Cited Q&A, Automated Workflow & AI Evaluation** platform built for mixed enterprise PDFs (**Contracts, Invoices, and Financial Reports** — including **scanned image-only PDFs**).

---

## Key Capabilities

1. **Multi-Modal Document Ingestion & OCR (`src/ingest.py`)**
   * Extracts native PDF text and structured tables via `pdfplumber`.
   * Automatically falls back to **Tesseract OCR** (`pytesseract`) on scanned image-only pages.
   * Auto-classifies documents (`Contract`, `Invoice`, `Financial Report`), extracts key fields (organization, dates, totals) and structured table line items into **SQLite**, and applies **Contextual Chunking** (attaching doc type, entity, and page headers to every chunk).
2. **Automated Business Workflows & Webhooks (`src/ingest.py`, `src/api.py`)**
   * **Table / Invoice Math Validation (`MATH_MISMATCH`)**: Checks whether extracted line items sum to the stated total (catches overbilling/OCR errors).
   * **Contract Expiry Monitoring (`CONTRACT_EXPIRING`)**: Flags contracts expiring within 60 days.
   * **Missing Mandatory Field Detection (`MISSING_FIELD`)**: Flags documents missing required fields (e.g., invoice date).
   * Fires structured **JSON Webhook alerts** on every violation (and on low-confidence answers), audited in SQLite and testable via `/webhook/receiver`.
3. **Hybrid Search Engine (`src/search.py`)**
   * Combines **BM25** (`rank-bm25`) for exact identifiers/codes with **Dense Transformer Embeddings** (`BAAI/bge-small-en-v1.5` via `fastembed`) for semantic paraphrasing.
   * Merges rankings cleanly using scale-invariant **Reciprocal Rank Fusion (RRF, k = 60)**.
4. **Cited Q&A + Deterministic SQL Router (`src/qa.py`)**
   * Routes numeric/aggregate questions (*"Which department had the lowest capital utilisation?"*, *"Total across all invoices?"*, *"Contracts expiring soonest?"*) to **read-only SQL** over extracted tables for 100% arithmetic accuracy.
   * Answers text/clause questions with inline page citations `[filename, p. X]` (works offline via extractive grounding, or plugs into **Gemini / OpenAI** via `.env`).
5. **AI Evaluation Harness & Statistical Benchmarking (`src/evals.py`)**
   * Benchmarks `bm25`, `semantic`, and `hybrid` on **40 curated ground-truth questions** (`keyword`, `semantic`, and `hybrid` categories) with **paired bootstrap significance testing (2,000 resamples)**.
6. **FastAPI Backend, SQL Observability & 4-Tab Streamlit Dashboard (`src/api.py`, `app.py`, `Dockerfile`)**
   * Logs every query (route, mode, faithfulness score, latency, thumbs-up/down feedback) into SQLite.
   * Interactive **SQL Explorer** and Dockerized deployment.

---

## Architecture

```text
PDFs (Native + Scanned)
   │
   ▼
[Ingestion & OCR]  pdfplumber + Tesseract OCR -> Classify -> Extract Fields & Tables
                   -> 3 Automated Checks (Math, Expiry, Missing Fields) -> Webhook Alerts
   │
   ▼
[Storage]          SQLite (documents, chunks, line_items, alerts, query_logs, webhook_events)
   │
   ├──► [Hybrid Search]  BM25 + BGE-small Embeddings -> Reciprocal Rank Fusion (RRF)
   │           │
   │           ▼
   └──► [Q&A Router]     Numeric/Aggregate -> SQL  |  Text/Clause -> Grounded RAG + [doc, p. X]
                                                     │
                                                     ▼
                         [FastAPI + Streamlit]  Observability Logs + 40-Q AI Eval Harness
```

---

## Measured AI Evaluation Results (40-Question Benchmark)

*Embedding backend: `fastembed (BAAI/bge-small-en-v1.5)` | Corpus: 8 multi-page enterprise PDFs (including 2 scanned OCR PDFs)*

| Retrieval Mode | Recall@3 | Recall@5 | MRR | Citation Acc | Answer Acc | Faithfulness | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 (Keyword)** | 0.975 | 1.000 | 0.944 | 0.900 | 0.825 | 1.000 | 0.4 ms |
| **Semantic (BGE-small)** | 1.000 | 1.000 | 0.933 | 0.875 | 0.850 | 1.000 | 8.3 ms |
| **Hybrid (BM25 + RRF)** | **1.000** | **1.000** | **0.963** | **0.925** | 0.825 | **1.000** | 8.5 ms |

* **Paired Bootstrap Test (Hybrid vs. BM25 MRR, 2,000 resamples):** `Δ = +0.0187`, 95% CI `[0.0000, 0.0500]`, `p = 0.2535` *(zero regression across any query; strict gains on paraphrased semantic queries)*.

### Failure Analysis & Iteration Log (What Failed → How We Fixed It)
1. **Multi-page entity dilution (Initial MRR: Semantic `0.812`, Hybrid `0.875`)**:
   * *Failure:* On 2-page contracts, vendor names appeared only on Page 1. When asked about a Page 2 clause (e.g., Acme Cloud data residency), dense embeddings ranked Page 1 above Page 2.
   * *Fix:* Reduced chunk window from `110` to `75` words and added **Contextual Chunk Headers** (`{doc_type} | {organization} | {filename} (Page N)`). Semantic MRR jumped from **`0.812` → `0.933`** (`+12.1 pts`) and Hybrid MRR jumped from **`0.875` → `0.963`** (`+8.8 pts`).
2. **Scanned OCR invoice line-item parsing**:
   * *Failure:* `pdfplumber.extract_tables()` returns empty on image-only scanned PDFs.
   * *Fix:* Added automatic Tesseract OCR fallback (`< 40` native chars) plus a regex fallback parser for numbered itemized charges so math validation works on scanned invoices too.
3. **Asymmetric RRF weighting**:
   * *Failure:* Weighting semantic ranks `1.25x` over BM25 caused semantic ties to override exact invoice ID matches (`INV-2026-209`).
   * *Fix:* Switched to symmetric RRF (`k = 60`) with a `1e-4` normalized score tie-breaker, lifting Citation Accuracy from **`0.750` → `0.925`**.

---

## Quickstart (Run Locally in 2 Minutes)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Regenerate the 8 sample PDFs (including 2 scanned OCR PDFs)
python scripts/create_sample_docs.py

# 3. Run the 40-question AI evaluation benchmark
python -m src.evals

# 4. Launch the Streamlit Dashboard (auto-ingests sample docs on first run)
streamlit run app.py

# 5. Or launch the FastAPI Backend (Swagger UI at http://localhost:8000/docs)
uvicorn src.api:app --reload

# 6. Run the automated test suite
pytest -v
```

### Run with Docker
```bash
docker compose up --build
# FastAPI Swagger UI -> http://localhost:8000/docs
# Streamlit Dashboard -> http://localhost:8501
```

### Enable an LLM (Optional)
Copy `.env.example` to `.env` and set either `GEMINI_API_KEY` or `OPENAI_API_KEY`. Without a key, DocuLens automatically uses its deterministic grounded extractive synthesizer so everything runs offline at zero cost.
