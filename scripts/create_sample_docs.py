"""
create_sample_docs.py — Generates a realistic, multi-domain enterprise PDF corpus
(Contracts, Invoices, Financial Reports) including 2 SCANNED image-only PDFs
so OCR, table extraction, math validation, expiry alerts, and hybrid search
can all be demonstrated end-to-end.

Also generates `data/eval_set.json` with 40 ground-truth evaluation questions.
"""

from __future__ import annotations

import json
import random
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample_docs"
EVAL_SET_PATH = PROJECT_ROOT / "data" / "eval_set.json"


def _styles():
    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "DocTitle", parent=styles["Heading1"], fontSize=15, spaceAfter=8, textColor=colors.HexColor("#1B365D")
    )
    heading = ParagraphStyle(
        "SectionHeading", parent=styles["Heading2"], fontSize=11.5, spaceBefore=10, spaceAfter=4,
        textColor=colors.HexColor("#2C5282")
    )
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=10, leading=14, spaceAfter=6)
    return title, heading, body


def _make_table(rows: list[list[str]], col_widths=None) -> Table:
    t = Table(rows, colWidths=col_widths)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return t


def _build_native_pdf(path: Path, elements: list) -> None:
    doc = SimpleDocTemplate(
        str(path), pagesize=letter, leftMargin=0.8 * inch, rightMargin=0.8 * inch,
        topMargin=0.8 * inch, bottomMargin=0.8 * inch
    )
    doc.build(elements)


def _render_scanned_pdf(path: Path, pages_lines: list[list[str]]) -> None:
    """
    Create a genuine image-only (scanned) PDF where pages contain rasterized text
    images with subtle scan noise. pdfplumber extracts 0 text, forcing OCR!
    """
    rng = random.Random(42)
    elements = []

    try:
        font_title = ImageFont.truetype("arialbd.ttf", 30)
        font_body = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font_title = ImageFont.load_default()
        font_body = ImageFont.load_default()

    for page_idx, lines in enumerate(pages_lines):
        img = Image.new("RGB", (1400, 1850), (248, 248, 245))
        draw = ImageDraw.Draw(img)

        # Light scan speckles so it looks like a real scanned document without hurting OCR
        for _ in range(400):
            x = rng.randint(0, 1399)
            y = rng.randint(0, 1849)
            draw.point((x, y), fill=(215, 215, 215))

        y_pos = 90
        for i, line in enumerate(lines):
            font = font_title if i == 0 else font_body
            draw.text((80, y_pos), line, fill=(20, 20, 20), font=font)
            y_pos += 52 if i == 0 else 42

        buf = BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        elements.append(RLImage(buf, width=6.8 * inch, height=9.0 * inch))
        if page_idx < len(pages_lines) - 1:
            elements.append(PageBreak())

    doc = SimpleDocTemplate(
        str(path), pagesize=letter, leftMargin=0.7 * inch, rightMargin=0.7 * inch,
        topMargin=0.6 * inch, bottomMargin=0.6 * inch
    )
    doc.build(elements)


def create_all_sample_docs() -> list[Path]:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    title_s, head_s, body_s = _styles()
    created: list[Path] = []

    # ------------------------------------------------------------------
    # 1. Contract — Acme Cloud Systems (Expiring soon -> triggers alert!)
    # ------------------------------------------------------------------
    p1 = SAMPLE_DIR / "contract_acme_cloud.pdf"
    _build_native_pdf(
        p1,
        [
            Paragraph("MASTER CLOUD SERVICES AGREEMENT", title_s),
            Paragraph("Document Type: Contract | Vendor: Acme Cloud Systems", body_s),
            Paragraph("Effective Date: 2026-01-15 | Expiry Date: 2027-01-15 | Contract Value: $240,000", body_s),
            Spacer(1, 8),
            Paragraph("1. Scope of Services and Service Level Agreement (SLA)", head_s),
            Paragraph(
                "Acme Cloud Systems agrees to provide managed Kubernetes clusters, vector database hosting, "
                "and encrypted archival object storage for Meridian Enterprise. Acme guarantees 99.9% monthly "
                "platform availability. If uptime drops below 99.9% in any billing cycle, the client receives "
                "a 15% service credit applied to the following monthly invoice.",
                body_s,
            ),
            Paragraph("2. Payment Terms and Late Fees", head_s),
            Paragraph(
                "All undisputed invoices issued by Acme Cloud Systems are payable within Net 30 calendar days "
                "from the invoice date via wire transfer or ACH. Overdue balances accrue late interest at 1.5% "
                "per month. Annual pricing is locked for 12 months with a maximum renewal uplift capped at 4%.",
                body_s,
            ),
            PageBreak(),
            Paragraph("3. Termination and Early Cancellation Conditions", head_s),
            Paragraph(
                "Either party may terminate this agreement for convenience by providing at least 45 days prior "
                "written notice to the other party. If Meridian Enterprise terminates prior to the Expiry Date "
                "without cause, an early exit fee equal to 10% of the remaining unpaid contract value applies. "
                "Upon termination, Acme must export all archived customer data in standard JSON/Parquet format "
                "within 14 business days.",
                body_s,
            ),
            Paragraph("4. Data Residency and Confidentiality", head_s),
            Paragraph(
                "All client documents and embeddings must remain strictly within Indian and US Tier-4 data "
                "centers encrypted with AES-256 at rest and TLS 1.3 in transit. Confidential information "
                "obligations survive for 5 years after agreement expiration.",
                body_s,
            ),
        ],
    )
    created.append(p1)

    # ------------------------------------------------------------------
    # 2. Contract — Vertex Facilities Ltd. (Active / Healthy)
    # ------------------------------------------------------------------
    p2 = SAMPLE_DIR / "contract_vertex_facilities.pdf"
    _build_native_pdf(
        p2,
        [
            Paragraph("FACILITY MAINTENANCE & HVAC SUPPORT AGREEMENT", title_s),
            Paragraph("Document Type: Contract | Vendor: Vertex Facilities Ltd.", body_s),
            Paragraph("Effective Date: 2026-08-30 | Expiry Date: 2027-08-30 | Contract Value: $185,000", body_s),
            Spacer(1, 8),
            Paragraph("1. Preventive Maintenance and Emergency Response", head_s),
            Paragraph(
                "Vertex Facilities Ltd. shall perform quarterly preventive maintenance across all commercial "
                "HVAC chillers, air-handling units, and building automation sensors at the Gurgaon and Chennai "
                "campuses. For critical equipment breakdowns or cooling failures, Vertex guarantees on-site "
                "technician dispatch within 4 hours on a 24/7 basis.",
                body_s,
            ),
            Paragraph("2. Commercial Terms and Invoicing", head_s),
            Paragraph(
                "Standard quarterly maintenance fees are billed in arrears with Net 45 payment terms. "
                "Replacement spare parts exceeding $3,000 require prior written approval from the Facility "
                "Operations Director before procurement.",
                body_s,
            ),
            PageBreak(),
            Paragraph("3. Safety Compliance and Insurance", head_s),
            Paragraph(
                "All Vertex technicians must comply with ISO 45001 workplace safety protocols and maintain "
                "valid electrical safety certifications. Vertex shall maintain commercial general liability "
                "insurance of at least $2,000,000 throughout the contract term.",
                body_s,
            ),
            Paragraph("4. Renewal and Termination", head_s),
            Paragraph(
                "This contract does not auto-renew. Written notice of 30 days is required for termination due "
                "to material breach if the breach remains uncured after a 15-day remediation window.",
                body_s,
            ),
        ],
    )
    created.append(p2)

    # ------------------------------------------------------------------
    # 3. Contract (SCANNED IMAGE PDF) — Orion Guard Corp. (Expiring soon!)
    # ------------------------------------------------------------------
    p3 = SAMPLE_DIR / "contract_orion_security_scanned.pdf"
    _render_scanned_pdf(
        p3,
        [
            [
                "PHYSICAL AND CYBER SECURITY SERVICES AGREEMENT",
                "Document Type: Contract",
                "Vendor: Orion Guard Corp",
                "Effective Date: 2026-01-05",
                "Expiry Date: 2027-01-05",
                "Contract Value: $120,000",
                "",
                "Section 1: Security Monitoring and Incident Escalation",
                "Orion Guard Corp provides 24x7 access control, CCTV archival,",
                "and Security Operations Center monitoring for all office premises.",
                "Any confirmed unauthorized entry or cybersecurity breach must be",
                "escalated to the Chief Information Security Officer within 2 hours",
                "of detection, followed by a root-cause report within 48 hours.",
            ],
            [
                "ORION GUARD CORP - TERMS CONTINUED",
                "",
                "Section 2: Payment and Audit Rights",
                "Monthly security retainer invoices are due within Net 30 days.",
                "Client retains the right to conduct semi-annual physical and",
                "penetration testing audits with 10 business days prior notice.",
                "",
                "Section 3: Termination Notice",
                "Either party may end this agreement by issuing 60 days advance",
                "written notice. Upon exit, Orion must revoke all guard badges",
                "and hand over encrypted CCTV footage logs within 5 business days.",
            ],
        ],
    )
    created.append(p3)

    # ------------------------------------------------------------------
    # 4. Invoice — Acme Cloud Systems (Math VALID: sum == $28,000)
    # ------------------------------------------------------------------
    p4 = SAMPLE_DIR / "invoice_acme_2026_104.pdf"
    _build_native_pdf(
        p4,
        [
            Paragraph("TAX INVOICE - INV-2026-104", title_s),
            Paragraph("Document Type: Invoice | Vendor: Acme Cloud Systems", body_s),
            Paragraph("Invoice Number: INV-2026-104 | Invoice Date: 2026-11-15 | Payment Terms: Net 30", body_s),
            Spacer(1, 10),
            _make_table(
                [
                    ["Line Item Description", "Quantity", "Amount (USD)"],
                    ["Managed Kubernetes Cluster Hosting", "1", "$18,500"],
                    ["Vector Database & Search Index Storage", "1", "$4,200"],
                    ["24/7 Enterprise Support Retainer", "1", "$3,800"],
                    ["AES-256 Key Management & Security Add-on", "1", "$1,500"],
                    ["Total Due", "", "$28,000"],
                ],
                col_widths=[3.8 * inch, 1.0 * inch, 1.5 * inch],
            ),
            Spacer(1, 10),
            Paragraph("Invoice Total: $28,000. Please reference INV-2026-104 on all wire transfers.", body_s),
        ],
    )
    created.append(p4)

    # ------------------------------------------------------------------
    # 5. Invoice — Vertex Facilities (MATH MISMATCH! Sum=$18,500 vs Stated=$21,000)
    # ------------------------------------------------------------------
    p5 = SAMPLE_DIR / "invoice_vertex_2026_209.pdf"
    _build_native_pdf(
        p5,
        [
            Paragraph("COMMERCIAL INVOICE - INV-2026-209", title_s),
            Paragraph("Document Type: Invoice | Vendor: Vertex Facilities Ltd.", body_s),
            Paragraph("Invoice Number: INV-2026-209 | Invoice Date: 2026-11-28 | Payment Terms: Net 45", body_s),
            Spacer(1, 10),
            _make_table(
                [
                    ["Line Item Description", "Quantity", "Amount (USD)"],
                    ["Quarterly HVAC Chiller Overhaul", "1", "$12,400"],
                    ["Air Handling Unit Duct Cleaning", "1", "$3,600"],
                    ["Building Automation Sensor Calibration", "1", "$2,500"],
                    ["Total Due", "", "$21,000"],
                ],
                col_widths=[3.8 * inch, 1.0 * inch, 1.5 * inch],
            ),
            Spacer(1, 10),
            Paragraph(
                "Invoice Total: $21,000. Work completed at Gurgaon and Chennai office facilities.",
                body_s,
            ),
        ],
    )
    created.append(p5)

    # ------------------------------------------------------------------
    # 6. Invoice (SCANNED IMAGE PDF) — Zenith Logistics (MISSING DATE alert!)
    # ------------------------------------------------------------------
    p6 = SAMPLE_DIR / "invoice_zenith_2026_311_scanned.pdf"
    _render_scanned_pdf(
        p6,
        [
            [
                "INVOICE - INV-2026-311",
                "Document Type: Invoice",
                "Vendor: Zenith Office Logistics",
                "Invoice Number: INV-2026-311",
                "Payment Terms: Net 30",
                "",
                "Itemized Charges:",
                "1. Archival Document Box Transport - $4,200",
                "2. Climate Controlled Warehouse Storage - $3,750",
                "3. Certified Paper Shredding and Disposal - $1,500",
                "",
                "Invoice Total: $9,450",
                "Remit payment to Zenith Office Logistics Operating Account.",
            ]
        ],
    )
    created.append(p6)

    # ------------------------------------------------------------------
    # 7. Financial Report — Capital Expenditure & Budget Utilisation (CEGIS-inspired!)
    # ------------------------------------------------------------------
    p7 = SAMPLE_DIR / "report_fy26_capital_expenditure.pdf"
    _build_native_pdf(
        p7,
        [
            Paragraph("FY2025-26 CAPITAL EXPENDITURE & BUDGET UTILISATION REPORT", title_s),
            Paragraph("Document Type: Financial Report | Organization: State Public Works Directorate", body_s),
            Paragraph("Report Date: 2026-04-30 | Total Budget: $50,000,000 | Total Actual Spend: $41,250,000", body_s),
            Spacer(1, 8),
            Paragraph("1. Executive Summary", head_s),
            Paragraph(
                "Across five major capital departments in FY2025-26, aggregate budget allocation stood at "
                "$50,000,000 and actual capital expenditure reached $41,250,000, representing an overall "
                "budget utilisation rate of 82.5%. Healthcare achieved the highest utilisation at 90.0%, "
                "driven by rapid diagnostic lab upgrades. Conversely, Rural Transport recorded the lowest "
                "utilisation at 57.0% primarily due to land acquisition clearances and contractor re-tendering delays.",
                body_s,
            ),
            PageBreak(),
            Paragraph("2. Department-wise Capital Expenditure Breakdown", head_s),
            Paragraph(
                "The table below summarizes budget allocation, actual expenditure, and utilisation percentage "
                "for every department in FY2025-26. All figures are in USD.",
                body_s,
            ),
            Spacer(1, 6),
            _make_table(
                [
                    ["Department", "Budget (USD)", "Actual Spend (USD)", "Utilisation (%)"],
                    ["Infrastructure", "$18,000,000", "$15,300,000", "85.0%"],
                    ["Healthcare", "$12,000,000", "$10,800,000", "90.0%"],
                    ["Education", "$9,000,000", "$7,200,000", "80.0%"],
                    ["IT & Digital", "$6,000,000", "$5,100,000", "85.0%"],
                    ["Rural Transport", "$5,000,000", "$2,850,000", "57.0%"],
                    ["Total", "$50,000,000", "$41,250,000", "82.5%"],
                ],
                col_widths=[1.8 * inch, 1.5 * inch, 1.6 * inch, 1.3 * inch],
            ),
            Spacer(1, 8),
            Paragraph("Report Total: $41,250,000 in verified departmental capital disbursements.", body_s),
            PageBreak(),
            Paragraph("3. Recommendations for Improving Fund Absorption", head_s),
            Paragraph(
                "To address recurring Q4 expenditure bunching and underutilisation in Rural Transport, the "
                "directorate recommends: (a) shifting to milestone-based quarterly disbursements, "
                "(b) pre-approving empanelled engineering contractors before fiscal year start, and "
                "(c) instituting monthly automated utilisation dashboards to flag projects lagging by more than 15%.",
                body_s,
            ),
        ],
    )
    created.append(p7)

    # ------------------------------------------------------------------
    # 8. Financial Report — Meridian Annual Financial & Risk Review
    # ------------------------------------------------------------------
    p8 = SAMPLE_DIR / "report_annual_finops_2026.pdf"
    _build_native_pdf(
        p8,
        [
            Paragraph("MERIDIAN ENTERPRISE - FY2026 ANNUAL FINANCIAL & RISK REVIEW", title_s),
            Paragraph("Document Type: Financial Report | Organization: Meridian Enterprise", body_s),
            Paragraph("Report Date: 2026-10-15 | Annual Revenue: $142,500,000", body_s),
            Spacer(1, 8),
            Paragraph("1. Financial Performance Highlights", head_s),
            Paragraph(
                "Meridian Enterprise delivered total FY2026 revenue of $142,500,000, up 14.2% year-over-year, "
                "with an operating margin of 21.4% and net income of $24,800,000. Strategic spending on "
                "cloud infrastructure and Generative AI document automation totaled $11,200,000 during the year, "
                "reducing manual invoice auditing time by 42%.",
                body_s,
            ),
            Paragraph("2. Key Risk Factors", head_s),
            Paragraph(
                "Principal operational risks include cloud vendor concentration with primary infrastructure "
                "providers, foreign exchange volatility across USD and INR billing streams, and tightening "
                "enterprise data privacy regulations.",
                body_s,
            ),
            PageBreak(),
            Paragraph("3. Quarterly Revenue Breakdown (FY2026)", head_s),
            Spacer(1, 6),
            _make_table(
                [
                    ["Quarter", "Revenue (USD)", "YoY Growth"],
                    ["Q1 FY2026", "$32,000,000", "11.5%"],
                    ["Q2 FY2026", "$34,500,000", "13.1%"],
                    ["Q3 FY2026", "$36,800,000", "15.4%"],
                    ["Q4 FY2026", "$39,200,000", "16.8%"],
                    ["Total", "$142,500,000", "14.2%"],
                ],
                col_widths=[2.0 * inch, 2.2 * inch, 1.8 * inch],
            ),
            Spacer(1, 10),
            Paragraph("4. Audit Committee & Compliance Certification", head_s),
            Paragraph(
                "External auditors completed the FY2026 review with zero material audit weaknesses. "
                "Meridian Enterprise maintained full SOC 2 Type II certification and ISO 27001 information "
                "security compliance across all document archival products. Report Total: $142,500,000.",
                body_s,
            ),
        ],
    )
    created.append(p8)

    _create_eval_set()
    return created


def _create_eval_set() -> None:
    """
    Create 40 curated ground-truth evaluation questions across 3 categories:
      - keyword  : exact codes, numbers, certifications (favors BM25)
      - semantic : paraphrased concepts with different wording (favors Embeddings)
      - hybrid   : specific entity/vendor + paraphrased concept (favors Hybrid RRF)
    """
    eval_items = [
        # --- Keyword / Exact Match Queries (10) ---
        {
            "id": "Q01", "category": "keyword",
            "question": "What is the total amount on invoice INV-2026-104?",
            "expected_doc": "invoice_acme_2026_104.pdf", "expected_page": 1,
            "expected_keywords": ["28,000", "INV-2026-104"],
        },
        {
            "id": "Q02", "category": "keyword",
            "question": "Which security certification did Meridian Enterprise maintain alongside ISO 27001?",
            "expected_doc": "report_annual_finops_2026.pdf", "expected_page": 2,
            "expected_keywords": ["SOC 2 Type II"],
        },
        {
            "id": "Q03", "category": "keyword",
            "question": "What is the stated Total Due on INV-2026-209?",
            "expected_doc": "invoice_vertex_2026_209.pdf", "expected_page": 1,
            "expected_keywords": ["21,000", "INV-2026-209"],
        },
        {
            "id": "Q04", "category": "keyword",
            "question": "What encryption standards are required for data at rest and in transit under Acme Cloud contract?",
            "expected_doc": "contract_acme_cloud.pdf", "expected_page": 2,
            "expected_keywords": ["AES-256", "TLS 1.3"],
        },
        {
            "id": "Q05", "category": "keyword",
            "question": "What ISO workplace safety standard must Vertex technicians follow?",
            "expected_doc": "contract_vertex_facilities.pdf", "expected_page": 2,
            "expected_keywords": ["ISO 45001"],
        },
        {
            "id": "Q06", "category": "keyword",
            "question": "How much was charged for Certified Paper Shredding on INV-2026-311?",
            "expected_doc": "invoice_zenith_2026_311_scanned.pdf", "expected_page": 1,
            "expected_keywords": ["1,500"],
        },
        {
            "id": "Q07", "category": "keyword",
            "question": "What was Meridian Enterprise revenue in Q4 FY2026?",
            "expected_doc": "report_annual_finops_2026.pdf", "expected_page": 2,
            "expected_keywords": ["39,200,000"],
        },
        {
            "id": "Q08", "category": "keyword",
            "question": "What was the actual spend and utilisation rate for Healthcare in FY2025-26?",
            "expected_doc": "report_fy26_capital_expenditure.pdf", "expected_page": 2,
            "expected_keywords": ["10,800,000", "90.0%"],
        },
        {
            "id": "Q09", "category": "keyword",
            "question": "What is the late payment interest rate charged by Acme Cloud Systems?",
            "expected_doc": "contract_acme_cloud.pdf", "expected_page": 1,
            "expected_keywords": ["1.5%"],
        },
        {
            "id": "Q10", "category": "keyword",
            "question": "How much was billed for Vector Database & Search Index Storage on INV-2026-104?",
            "expected_doc": "invoice_acme_2026_104.pdf", "expected_page": 1,
            "expected_keywords": ["4,200"],
        },

        # --- Semantic / Paraphrased Queries (15) ---
        {
            "id": "Q11", "category": "semantic",
            "question": "How far in advance must we send a letter to cancel our cloud hosting contract early?",
            "expected_doc": "contract_acme_cloud.pdf", "expected_page": 2,
            "expected_keywords": ["45 days"],
        },
        {
            "id": "Q12", "category": "semantic",
            "question": "What penalty applies if we walk away from the cloud provider before the term ends?",
            "expected_doc": "contract_acme_cloud.pdf", "expected_page": 2,
            "expected_keywords": ["10%"],
        },
        {
            "id": "Q13", "category": "semantic",
            "question": "How fast must unauthorized break-ins or cyber attacks be reported to leadership?",
            "expected_doc": "contract_orion_security_scanned.pdf", "expected_page": 1,
            "expected_keywords": ["2 hours"],
        },
        {
            "id": "Q14", "category": "semantic",
            "question": "Which government division struggled the most to spend its allocated money and why?",
            "expected_doc": "report_fy26_capital_expenditure.pdf", "expected_page": 1,
            "expected_keywords": ["Rural Transport", "57.0%"],
        },
        {
            "id": "Q15", "category": "semantic",
            "question": "How quickly must a repair crew arrive on site if the building air conditioning breaks down?",
            "expected_doc": "contract_vertex_facilities.pdf", "expected_page": 1,
            "expected_keywords": ["4 hours"],
        },
        {
            "id": "Q16", "category": "semantic",
            "question": "What compensation do we get if cloud servers go down below the promised reliability level?",
            "expected_doc": "contract_acme_cloud.pdf", "expected_page": 1,
            "expected_keywords": ["15%", "99.9%"],
        },
        {
            "id": "Q17", "category": "semantic",
            "question": "What steps were suggested to prevent end-of-year spending rush in public capital projects?",
            "expected_doc": "report_fy26_capital_expenditure.pdf", "expected_page": 3,
            "expected_keywords": ["milestone-based", "quarterly"],
        },
        {
            "id": "Q18", "category": "semantic",
            "question": "How much did investing in AI paperwork automation cut down manual invoice review effort?",
            "expected_doc": "report_annual_finops_2026.pdf", "expected_page": 1,
            "expected_keywords": ["42%"],
        },
        {
            "id": "Q19", "category": "semantic",
            "question": "How long do secrecy obligations remain active after the cloud agreement ends?",
            "expected_doc": "contract_acme_cloud.pdf", "expected_page": 2,
            "expected_keywords": ["5 years"],
        },
        {
            "id": "Q20", "category": "semantic",
            "question": "What is the minimum liability insurance coverage required from the building maintenance contractor?",
            "expected_doc": "contract_vertex_facilities.pdf", "expected_page": 2,
            "expected_keywords": ["2,000,000"],
        },
        {
            "id": "Q21", "category": "semantic",
            "question": "Who needs to sign off before buying expensive spare parts for building cooling equipment?",
            "expected_doc": "contract_vertex_facilities.pdf", "expected_page": 1,
            "expected_keywords": ["3,000", "Facility Operations Director"],
        },
        {
            "id": "Q22", "category": "semantic",
            "question": "What format must our archived files be returned in after ending the cloud contract?",
            "expected_doc": "contract_acme_cloud.pdf", "expected_page": 2,
            "expected_keywords": ["JSON", "Parquet", "14"],
        },
        {
            "id": "Q23", "category": "semantic",
            "question": "How many days does the security vendor have to hand over surveillance footage after exit?",
            "expected_doc": "contract_orion_security_scanned.pdf", "expected_page": 2,
            "expected_keywords": ["5 business days"],
        },
        {
            "id": "Q24", "category": "semantic",
            "question": "What major business threats did Meridian highlight regarding currencies and suppliers?",
            "expected_doc": "report_annual_finops_2026.pdf", "expected_page": 1,
            "expected_keywords": ["vendor concentration", "foreign exchange"],
        },
        {
            "id": "Q25", "category": "semantic",
            "question": "Did external reviewers discover any serious flaws in Meridian financial controls?",
            "expected_doc": "report_annual_finops_2026.pdf", "expected_page": 2,
            "expected_keywords": ["zero material audit weaknesses"],
        },

        # --- Hybrid Queries: Entity/Specific Term + Paraphrased Concept (15) ---
        {
            "id": "Q26", "category": "hybrid",
            "question": "How many days notice is required to cancel the Orion Guard Corp security contract?",
            "expected_doc": "contract_orion_security_scanned.pdf", "expected_page": 2,
            "expected_keywords": ["60 days"],
        },
        {
            "id": "Q27", "category": "hybrid",
            "question": "Does the Vertex Facilities agreement renew automatically at the end of its term?",
            "expected_doc": "contract_vertex_facilities.pdf", "expected_page": 2,
            "expected_keywords": ["not auto-renew"],
        },
        {
            "id": "Q28", "category": "hybrid",
            "question": "What is the maximum annual price increase allowed when renewing Acme Cloud Systems?",
            "expected_doc": "contract_acme_cloud.pdf", "expected_page": 1,
            "expected_keywords": ["4%"],
        },
        {
            "id": "Q29", "category": "hybrid",
            "question": "What payment window applies to Vertex Facilities Ltd quarterly bills?",
            "expected_doc": "contract_vertex_facilities.pdf", "expected_page": 1,
            "expected_keywords": ["Net 45"],
        },
        {
            "id": "Q30", "category": "hybrid",
            "question": "How often can we run penetration testing audits under the Orion Guard agreement?",
            "expected_doc": "contract_orion_security_scanned.pdf", "expected_page": 2,
            "expected_keywords": ["semi-annual", "10 business days"],
        },
        {
            "id": "Q31", "category": "hybrid",
            "question": "Which two cities are covered by Vertex Facilities HVAC maintenance?",
            "expected_doc": "contract_vertex_facilities.pdf", "expected_page": 1,
            "expected_keywords": ["Gurgaon", "Chennai"],
        },
        {
            "id": "Q32", "category": "hybrid",
            "question": "How much did Zenith Office Logistics charge for climate controlled storage?",
            "expected_doc": "invoice_zenith_2026_311_scanned.pdf", "expected_page": 1,
            "expected_keywords": ["3,750"],
        },
        {
            "id": "Q33", "category": "hybrid",
            "question": "What was Meridian Enterprise operating margin and net income in FY2026?",
            "expected_doc": "report_annual_finops_2026.pdf", "expected_page": 1,
            "expected_keywords": ["21.4%", "24,800,000"],
        },
        {
            "id": "Q34", "category": "hybrid",
            "question": "What percentage threshold triggers a lagging project alert in the capital expenditure recommendations?",
            "expected_doc": "report_fy26_capital_expenditure.pdf", "expected_page": 3,
            "expected_keywords": ["15%"],
        },
        {
            "id": "Q35", "category": "hybrid",
            "question": "What was the IT & Digital department capital budget and actual expenditure?",
            "expected_doc": "report_fy26_capital_expenditure.pdf", "expected_page": 2,
            "expected_keywords": ["6,000,000", "5,100,000"],
        },
        {
            "id": "Q36", "category": "hybrid",
            "question": "Within how many hours must Orion Guard submit a root-cause report after an incident?",
            "expected_doc": "contract_orion_security_scanned.pdf", "expected_page": 1,
            "expected_keywords": ["48 hours"],
        },
        {
            "id": "Q37", "category": "hybrid",
            "question": "How much did Vertex Facilities bill for Quarterly HVAC Chiller Overhaul on INV-2026-209?",
            "expected_doc": "invoice_vertex_2026_209.pdf", "expected_page": 1,
            "expected_keywords": ["12,400"],
        },
        {
            "id": "Q38", "category": "hybrid",
            "question": "What was the overall capital budget utilisation rate across all departments in FY2025-26?",
            "expected_doc": "report_fy26_capital_expenditure.pdf", "expected_page": 1,
            "expected_keywords": ["82.5%"],
        },
        {
            "id": "Q39", "category": "hybrid",
            "question": "Where must Acme Cloud Systems store client documents and embeddings?",
            "expected_doc": "contract_acme_cloud.pdf", "expected_page": 2,
            "expected_keywords": ["Indian", "US"],
        },
        {
            "id": "Q40", "category": "hybrid",
            "question": "How much did Meridian Enterprise spend on cloud infrastructure and GenAI document automation?",
            "expected_doc": "report_annual_finops_2026.pdf", "expected_page": 1,
            "expected_keywords": ["11,200,000"],
        },
    ]

    EVAL_SET_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_SET_PATH.write_text(json.dumps(eval_items, indent=2), encoding="utf-8")


if __name__ == "__main__":
    docs = create_all_sample_docs()
    print(f"Generated {len(docs)} sample PDFs in {SAMPLE_DIR}")
    print(f"Generated 40 evaluation questions in {EVAL_SET_PATH}")
