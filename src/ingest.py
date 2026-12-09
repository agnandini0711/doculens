"""
ingest.py — Document Ingestion, OCR, Classification, Table Extraction & Validation.

Pipeline for each PDF:
  1. Extract native text + tables with pdfplumber; fall back to Tesseract OCR on scanned pages.
  2. Auto-classify document type (Contract / Invoice / Financial Report).
  3. Extract structured fields (vendor/org, dates, total) and table line items into SQLite.
  4. Split pages into overlapping chunks with exact page numbers for citation-grounded search.
  5. Run 3 automated workflow checks (math sum validation, contract expiry, missing fields)
     and fire JSON webhook alerts whenever an issue is detected.
"""

from __future__ import annotations

import os
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

import httpx
import pdfplumber
import pytesseract

from src.db import (
    DEFAULT_DB_PATH,
    clear_document,
    get_connection,
    init_db,
    log_webhook_event,
    utc_now,
)

# Automatically locate Tesseract binary on Windows if not already in PATH
_WIN_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
if _WIN_TESSERACT.exists():
    pytesseract.pytesseract.tesseract_cmd = str(_WIN_TESSERACT)


def _parse_money(text: str | None) -> float | None:
    """Convert strings like '$18,500' or '$41,250,000.00' into a float."""
    if not text:
        return None
    m = re.search(r"\$\s*([\d,]+(?:\.\d+)?)", str(text))
    if not m:
        return None
    return float(m.group(1).replace(",", ""))


def _parse_pct(text: str | None) -> float | None:
    if not text:
        return None
    m = re.search(r"([\d.]+)\s*%", str(text))
    return float(m.group(1)) if m else None


def extract_pdf_pages(pdf_path: Path) -> tuple[list[dict[str, Any]], bool]:
    """
    Extract text and tables from every page of a PDF.
    If a page has fewer than 40 native characters, render it as an image and run Tesseract OCR.
    """
    pages: list[dict[str, Any]] = []
    used_ocr = False

    with pdfplumber.open(str(pdf_path)) as pdf:
        for idx, page in enumerate(pdf.pages, start=1):
            text = (page.extract_text() or "").strip()
            tables = page.extract_tables() or []

            if len(text) < 40:
                # Scanned / image-only page -> run real OCR via Tesseract
                img = page.to_image(resolution=200).original
                text = pytesseract.image_to_string(img).strip()
                used_ocr = True

            pages.append(
                {
                    "page_number": idx,
                    "text": text,
                    "tables": tables,
                }
            )
    return pages, used_ocr


def classify_document(full_text: str, filename: str) -> str:
    """Simple, transparent keyword-based document classifier."""
    fname_low = filename.lower()
    low = f"{fname_low} {full_text}".lower()
    invoice_signals = (
        "document type: invoice",
        "invoice number",
        "invoice no",
        "invoice #",
        "tax invoice",
        "bill to",
        "amount due",
        "balance due",
        "subtotal",
        "line item",
    )
    if "invoice" in fname_low or ("invoice" in low and any(s in low for s in invoice_signals)):
        return "Invoice"
    contract_signals = (
        "document type: contract",
        "termination",
        "expiry date",
        "effective date",
        "master services agreement",
        "service level agreement",
        "confidentiality",
        "indemnif",
    )
    if "contract" in fname_low or "agreement" in fname_low or (
        ("agreement" in low or "contract" in low) and any(s in low for s in contract_signals)
    ):
        return "Contract"
    return "Financial Report"


def extract_metadata(full_text: str, doc_type: str) -> dict[str, Any]:
    """Extract key structured business fields using clean regular expressions."""
    org = None
    m_org = re.search(r"(?:Vendor|Organization)\s*:\s*([^\n|]+)", full_text, re.IGNORECASE)
    if m_org:
        org = m_org.group(1).strip().rstrip(".")

    doc_date = None
    m_date = re.search(
        r"(?:Invoice Date|Effective Date|Report Date)\s*:\s*(\d{4}-\d{2}-\d{2})",
        full_text,
        re.IGNORECASE,
    )
    if m_date:
        doc_date = m_date.group(1)

    expiry_date = None
    m_exp = re.search(r"Expiry Date\s*:\s*(\d{4}-\d{2}-\d{2})", full_text, re.IGNORECASE)
    if m_exp:
        expiry_date = m_exp.group(1)

    stated_total = None
    total_patterns = [
        r"Invoice Total\s*:\s*(\$[\d,]+(?:\.\d+)?)",
        r"Total Due\s+(\$[\d,]+(?:\.\d+)?)",
        r"Contract Value\s*:\s*(\$[\d,]+(?:\.\d+)?)",
        r"Report Total\s*:\s*(\$[\d,]+(?:\.\d+)?)",
        r"Total Actual Spend\s*:\s*(\$[\d,]+(?:\.\d+)?)",
        r"Annual Revenue\s*:\s*(\$[\d,]+(?:\.\d+)?)",
    ]
    for pat in total_patterns:
        m_tot = re.search(pat, full_text, re.IGNORECASE)
        if m_tot:
            stated_total = _parse_money(m_tot.group(1))
            if stated_total is not None:
                break

    return {
        "organization": org,
        "doc_date": doc_date,
        "expiry_date": expiry_date,
        "stated_total": stated_total,
    }


def extract_line_items(pages: list[dict[str, Any]], doc_type: str) -> list[dict[str, Any]]:
    """
    Extract structured line items from pdfplumber tables (native PDFs)
    or numbered charge lines (scanned OCR invoices).
    """
    items: list[dict[str, Any]] = []

    for page in pages:
        for table in page["tables"]:
            if not table or len(table) < 2:
                continue
            headers = [str(h or "").strip().lower() for h in table[0]]
            for row in table[1:]:
                cells = [str(c or "").strip() for c in row]
                if not cells or not cells[0]:
                    continue
                first_low = cells[0].lower()
                if first_low.startswith("total"):
                    continue

                # Case A: Capital Expenditure table (Department | Budget | Actual Spend | Utilisation)
                if len(cells) >= 4 and "budget" in " ".join(headers):
                    budget = _parse_money(cells[1])
                    actual = _parse_money(cells[2])
                    util = _parse_pct(cells[3])
                    if actual is not None:
                        items.append(
                            {
                                "item_name": cells[0],
                                "budget_amount": budget,
                                "amount": actual,
                                "utilisation_pct": util,
                            }
                        )
                # Case B: Invoice or Quarterly Revenue table (Item | ... | Amount)
                else:
                    amount = None
                    for c in reversed(cells[1:]):
                        val = _parse_money(c)
                        if val is not None:
                            amount = val
                            break
                    if amount is not None:
                        items.append(
                            {
                                "item_name": cells[0],
                                "budget_amount": None,
                                "amount": amount,
                                "utilisation_pct": None,
                            }
                        )

    # Fallback for scanned OCR invoices where items are plain numbered lines: "1. Desc - $4,200"
    if not items and doc_type == "Invoice":
        for page in pages:
            for line in page["text"].splitlines():
                m = re.match(r"^\s*\d+\.\s*(.+?)\s*[-–:]\s*(\$[\d,]+(?:\.\d+)?)", line)
                if m:
                    val = _parse_money(m.group(2))
                    if val is not None:
                        items.append(
                            {
                                "item_name": m.group(1).strip(),
                                "budget_amount": None,
                                "amount": val,
                                "utilisation_pct": None,
                            }
                        )
    return items


def chunk_text(text: str, chunk_size: int = 110, overlap: int = 25) -> list[str]:
    """Split page text into overlapping word windows so context is preserved across boundaries."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + chunk_size])
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(words):
            break
    return chunks


def fire_webhook(event_type: str, payload: dict[str, Any], db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """
    Send a JSON alert payload to an external WEBHOOK_URL if configured,
    and always record it in SQLite so alerts can be audited in the UI.
    """
    webhook_url = os.getenv("WEBHOOK_URL", "").strip()
    status_code = 200
    if webhook_url:
        try:
            resp = httpx.post(webhook_url, json={"event_type": event_type, **payload}, timeout=4.0)
            status_code = resp.status_code
        except Exception:
            status_code = 0
    log_webhook_event(event_type=event_type, payload=payload, status_code=status_code, db_path=db_path)


def run_validation_checks(
    filename: str,
    doc_type: str,
    metadata: dict[str, Any],
    computed_sum: float | None,
    reference_date: date | None = None,
) -> list[dict[str, str]]:
    """
    Automated business workflow checks:
      1. MATH_MISMATCH     : Extracted line items do not sum to the stated total.
      2. CONTRACT_EXPIRING : Contract expires within 60 days (or is already expired).
      3. MISSING_FIELD     : Mandatory metadata field (date, vendor, or total) is missing.
    """
    alerts: list[dict[str, str]] = []
    today = reference_date or date.today()
    stated_total = metadata.get("stated_total")

    # Check 1: Table / Invoice sum validation
    if computed_sum is not None and stated_total is not None:
        diff = abs(computed_sum - stated_total)
        if diff > 1.0:
            alerts.append(
                {
                    "alert_type": "MATH_MISMATCH",
                    "severity": "HIGH",
                    "message": (
                        f"Extracted line items sum to ${computed_sum:,.2f}, which differs from "
                        f"stated total ${stated_total:,.2f} (discrepancy: ${diff:,.2f})."
                    ),
                }
            )

    # Check 2: Contract expiry monitoring (60-day lookahead)
    if doc_type == "Contract" and metadata.get("expiry_date"):
        try:
            exp = datetime.strptime(metadata["expiry_date"], "%Y-%m-%d").date()
            days_left = (exp - today).days
            if days_left <= 60:
                sev = "HIGH" if days_left <= 30 else "MEDIUM"
                status = f"expired {abs(days_left)} days ago" if days_left < 0 else f"expires in {days_left} days"
                alerts.append(
                    {
                        "alert_type": "CONTRACT_EXPIRING",
                        "severity": sev,
                        "message": f"Contract with {metadata.get('organization') or 'vendor'} ({metadata['expiry_date']}) {status}.",
                    }
                )
        except ValueError:
            pass

    # Check 3: Missing mandatory fields
    required = {
        "Invoice": ["organization", "doc_date", "stated_total"],
        "Contract": ["organization", "expiry_date", "stated_total"],
        "Financial Report": ["organization", "doc_date"],
    }.get(doc_type, ["organization"])

    missing = [field for field in required if not metadata.get(field)]
    if missing:
        alerts.append(
            {
                "alert_type": "MISSING_FIELD",
                "severity": "MEDIUM",
                "message": f"Missing required {doc_type} field(s): {', '.join(missing)}.",
            }
        )

    return alerts


def ingest_pdf(
    pdf_path: Path | str,
    db_path: Path | str = DEFAULT_DB_PATH,
    chunk_size: int = 75,
    overlap: int = 20,
) -> dict[str, Any]:
    """Ingest a single PDF end-to-end into SQLite and return a summary dict."""
    init_db(db_path)
    pdf_path = Path(pdf_path)
    filename = pdf_path.name

    pages, used_ocr = extract_pdf_pages(pdf_path)
    full_text = "\n\n".join(p["text"] for p in pages)
    doc_type = classify_document(full_text, filename)
    metadata = extract_metadata(full_text, doc_type)
    line_items = extract_line_items(pages, doc_type)

    computed_sum = round(sum(item["amount"] for item in line_items), 2) if line_items else None
    math_valid = None
    if computed_sum is not None and metadata["stated_total"] is not None:
        math_valid = 1 if abs(computed_sum - metadata["stated_total"]) <= 1.0 else 0

    alerts = run_validation_checks(filename, doc_type, metadata, computed_sum)

    # Save cleanly to SQLite (replace previous version if re-ingested)
    clear_document(filename, db_path)
    conn = get_connection(db_path)
    cur = conn.cursor()

    cur.execute(
        """
        INSERT INTO documents
            (filename, doc_type, organization, doc_date, expiry_date,
             stated_total, computed_sum, math_valid, page_count, used_ocr, ingested_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            filename,
            doc_type,
            metadata["organization"],
            metadata["doc_date"],
            metadata["expiry_date"],
            metadata["stated_total"],
            computed_sum,
            math_valid,
            len(pages),
            int(used_ocr),
            utc_now(),
        ),
    )
    doc_id = cur.lastrowid

    chunk_count = 0
    org_label = metadata["organization"] or filename
    for page in pages:
        header = f"{doc_type} | {org_label} | {filename} (Page {page['page_number']}): "
        for idx, piece in enumerate(chunk_text(page["text"], chunk_size=chunk_size, overlap=overlap)):
            contextual_piece = f"{header}{piece}"
            cur.execute(
                """
                INSERT INTO chunks (doc_id, filename, doc_type, page_number, chunk_index, text)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (doc_id, filename, doc_type, page["page_number"], idx, contextual_piece),
            )
            chunk_count += 1

    for item in line_items:
        cur.execute(
            """
            INSERT INTO line_items
                (doc_id, filename, doc_type, item_name, budget_amount, amount, utilisation_pct)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id,
                filename,
                doc_type,
                item["item_name"],
                item["budget_amount"],
                item["amount"],
                item["utilisation_pct"],
            ),
        )

    for alert in alerts:
        cur.execute(
            """
            INSERT INTO alerts (filename, alert_type, severity, message, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (filename, alert["alert_type"], alert["severity"], alert["message"], utc_now()),
        )

    conn.commit()
    conn.close()

    # Fire webhook notifications for any raised workflow alerts
    for alert in alerts:
        fire_webhook(
            event_type=alert["alert_type"],
            payload={"filename": filename, "doc_type": doc_type, **alert},
            db_path=db_path,
        )

    return {
        "filename": filename,
        "doc_type": doc_type,
        "organization": metadata["organization"],
        "pages": len(pages),
        "chunks": chunk_count,
        "line_items": len(line_items),
        "used_ocr": used_ocr,
        "math_valid": None if math_valid is None else bool(math_valid),
        "alerts": alerts,
    }


def ingest_directory(folder: Path | str, db_path: Path | str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Ingest all PDFs in a folder."""
    folder = Path(folder)
    results = []
    for pdf_file in sorted(folder.glob("*.pdf")):
        results.append(ingest_pdf(pdf_file, db_path=db_path))
    return results
