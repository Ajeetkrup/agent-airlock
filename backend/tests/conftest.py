"""Shared pytest fixtures and synthetic PyMuPDF test helpers for AgentAirlock."""

from __future__ import annotations

import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pymupdf
import pytest

BACKEND_ROOT = Path(__file__).resolve().parent.parent
NER_MODEL_DIR = BACKEND_ROOT / "models" / "ner"
INJECTION_MODEL_DIR = BACKEND_ROOT / "models" / "injection"
TEST_REVIEWER_TOKEN = secrets.token_urlsafe(24)


def make_split_span_pdf() -> bytes:
    """Create a 2-page PDF with person/org names and an SSN split across 3 adjacent PDF spans."""
    doc = pymupdf.open()
    try:
        p0 = doc.new_page(width=612, height=792)
        p0.insert_text(
            (72, 72),
            "Patient Intake Summary - Northstar Health",
            fontname="helv",
            fontsize=14,
        )
        p0.insert_text(
            (72, 108),
            "Attending Physician: Dr. Elena Vance at Northstar Health",
            fontname="helv",
            fontsize=11,
        )
        p0.insert_text(
            (72, 132),
            "Settlement IBAN: DE89370400440532013000 | Email: elena.vance@northstar.example",
            fontname="helv",
            fontsize=11,
        )
        # Deliberately split SSN across 3 separate PDF spans on the exact same baseline
        # (alternating color slightly so PyMuPDF preserves 3 genuinely distinct text spans).
        y = 160.0
        x = 72.0
        for chunk, color in (
            ("Taxpayer SSN: ", (0.0, 0.0, 0.0)),
            ("123-", (0.02, 0.02, 0.02)),
            ("45-", (0.0, 0.0, 0.0)),
            ("6789", (0.02, 0.02, 0.02)),
        ):
            p0.insert_text((x, y), chunk, fontname="helv", fontsize=11, color=color)
            x += pymupdf.get_text_length(chunk, fontname="helv", fontsize=11)

        p1 = doc.new_page(width=612, height=792)
        p1.insert_text(
            (72, 72),
            "Page 2 Addendum - Secondary Reviewer Marcus Sterling",
            fontname="helv",
            fontsize=12,
        )
        return doc.tobytes()
    finally:
        doc.close()


def make_overflow_pages_pdf(page_count: int = 26) -> bytes:
    """Create a synthetic PDF exceeding the 25-page safety cap."""
    doc = pymupdf.open()
    try:
        for i in range(page_count):
            page = doc.new_page(width=612, height=792)
            page.insert_text(
                (72, 72),
                f"Overflow Test Page {i + 1} of {page_count}",
                fontname="helv",
                fontsize=12,
            )
        return doc.tobytes()
    finally:
        doc.close()


def make_hybrid_scan_pdf() -> bytes:
    """Create a 1-page PDF with >60% raster image area and a short watermark (< 50 chars)."""
    doc = pymupdf.open()
    try:
        page = doc.new_page(width=612, height=792)
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 400, 500), False)
        pix.clear_with(220)
        page.insert_image(pymupdf.Rect(50, 80, 562, 710), pixmap=pix)
        page.insert_text((180, 48), "CONFIDENTIAL SCAN", fontname="helv", fontsize=14)
        return doc.tobytes()
    finally:
        doc.close()


def make_oversized_pdf_payload(size_bytes: int = 10_485_760 + 8192) -> bytes:
    """Create a payload strictly larger than the 10 MiB MAX_UPLOAD_BYTES limit."""
    header = b"%PDF-1.4\n%Oversized payload test\n"
    return header + (b"A" * (size_bytes - len(header)))


def make_pdf_with_indirect_link_js() -> bytes:
    """Create a PDF with a Link annotation whose /A points indirectly to a /JavaScript action."""
    doc = pymupdf.open()
    try:
        page = doc.new_page(width=612, height=792)
        page.insert_text(
            (72, 72),
            "Synthetic clinical summary containing an indirect Link JS action.",
            fontname="helv",
            fontsize=11,
        )
        js_xref = doc.get_new_xref()
        doc.update_object(js_xref, "<< /S /JavaScript /JS (app.alert('indirect-link')) >>")
        annot_xref = doc.get_new_xref()
        doc.update_object(
            annot_xref,
            f"<< /Type /Annot /Subtype /Link /Rect [72 60 200 80] /A {js_xref} 0 R >>",
        )
        doc.xref_set_key(page.xref, "Annots", f"[{annot_xref} 0 R]")
        return doc.tobytes()
    finally:
        doc.close()


def make_pdf_with_inline_catalog_aa_js() -> bytes:
    """Create a PDF with an inline catalog /AA dictionary containing a /JavaScript action."""
    doc = pymupdf.open()
    try:
        page = doc.new_page(width=612, height=792)
        page.insert_text(
            (72, 72),
            "Synthetic PDF with inline catalog Additional Actions (/AA) JavaScript payload.",
            fontname="helv",
            fontsize=11,
        )
        cat_xref = doc.pdf_catalog()
        doc.xref_set_key(cat_xref, "AA", "<< /WC << /S /JavaScript /JS (app.alert('aa')) >> >>")
        return doc.tobytes()
    finally:
        doc.close()


def make_pdf_with_page_aa_launch() -> bytes:
    """Create a PDF with a page-level /AA dictionary containing a /Launch action."""
    doc = pymupdf.open()
    try:
        page = doc.new_page(width=612, height=792)
        page.insert_text(
            (72, 72),
            "Synthetic PDF with page-level /AA Launch action payload.",
            fontname="helv",
            fontsize=11,
        )
        doc.xref_set_key(page.xref, "AA", "<< /O << /S /Launch /F (calc.exe) >> >>")
        return doc.tobytes()
    finally:
        doc.close()


def make_pdf_with_hex_escaped_js() -> bytes:
    """Create a PDF whose raw bytes obfuscate /JavaScript and /JS with #XX hex escapes."""
    doc = pymupdf.open()
    try:
        page = doc.new_page(width=612, height=792)
        page.insert_text(
            (72, 72),
            "Synthetic PDF using #XX hex-escaped PDF name tokens for JavaScript.",
            fontname="helv",
            fontsize=11,
        )
        js_xref = doc.get_new_xref()
        doc.update_object(js_xref, "<< /S /JavaScript /JS (app.alert('hex')) >>")
        cat_xref = doc.pdf_catalog()
        doc.xref_set_key(cat_xref, "OpenAction", f"{js_xref} 0 R")
        raw = doc.tobytes()
    finally:
        doc.close()
    obfuscated = raw.replace(b"/JavaScript", b"/#4AavaScript").replace(b"/JS", b"/#4A#53")
    assert b"/JavaScript" not in obfuscated and b"/JS" not in obfuscated
    return obfuscated


def make_encrypted_pdf() -> bytes:
    """Create an AES-256 password-encrypted PDF."""
    doc = pymupdf.open()
    try:
        page = doc.new_page(width=612, height=792)
        page.insert_text((72, 72), "Password protected document content.", fontname="helv", fontsize=11)
        return doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw=secrets.token_urlsafe(24),
            owner_pw=secrets.token_urlsafe(24),
        )
    finally:
        doc.close()


def make_pdf_with_form_widget_pii() -> bytes:
    """Create a PDF with an AcroForm text widget containing raw PII/PHI."""
    doc = pymupdf.open()
    try:
        page = doc.new_page(width=612, height=792)
        page.insert_text(
            (72, 72),
            "Clinical Trial Form Intake - Verify all form fields are masked prior to LLM egress.",
            fontname="helv",
            fontsize=11,
        )
        widget = pymupdf.Widget()
        widget.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
        widget.field_name = "subject_identity"
        widget.field_value = "Dr. Elena Vance SSN 123-45-6789"
        widget.rect = pymupdf.Rect(72, 110, 380, 140)
        page.add_widget(widget)
        return doc.tobytes()
    finally:
        doc.close()


def make_oversized_mediabox_hidden_by_cropbox_pdf() -> bytes:
    """Create a PDF with a 10000x10000 MediaBox hidden behind a standard 612x792 CropBox."""
    doc = pymupdf.open()
    try:
        page = doc.new_page(width=10000, height=10000)
        page.set_cropbox(pymupdf.Rect(0, 0, 612, 792))
        page.insert_text(
            (72, 72),
            "Oversized MediaBox hidden behind a standard Letter CropBox.",
            fontname="helv",
            fontsize=11,
        )
        return doc.tobytes()
    finally:
        doc.close()


def make_benign_pdf_with_js_and_launch_urls() -> bytes:
    """Create a benign PDF with /Title (Senior React/JS Engineer Resume) and benign /js/ & /launch/ URLs (R2-M3)."""
    doc = pymupdf.open()
    try:
        doc.set_metadata({"title": "Senior React/JS Engineer Resume"})
        page = doc.new_page(width=612, height=792)
        page.insert_text(
            (72, 72),
            "Candidate Dr. Elena Vance - Senior React/JS Engineer Resume and Architecture Links.",
            fontname="helv",
            fontsize=11,
        )
        page.insert_link(
            {
                "kind": pymupdf.LINK_URI,
                "from": pymupdf.Rect(72, 100, 320, 120),
                "uri": "https://nextjs.org/docs/js/routing",
            }
        )
        page.insert_link(
            {
                "kind": pymupdf.LINK_URI,
                "from": pymupdf.Rect(72, 130, 320, 150),
                "uri": "https://acme.example.com/launch/2026",
            }
        )
        return doc.tobytes()
    finally:
        doc.close()


def make_pdf_with_javascript_uri_link() -> bytes:
    """Create a malicious PDF containing a Link annotation with /URI (javascript:app.alert(1)) (R2-M3)."""
    doc = pymupdf.open()
    try:
        page = doc.new_page(width=612, height=792)
        page.insert_text(
            (72, 72),
            "Clinical compliance addendum containing a dangerous javascript URI hyperlink.",
            fontname="helv",
            fontsize=11,
        )
        page.insert_link(
            {
                "kind": pymupdf.LINK_URI,
                "from": pymupdf.Rect(72, 100, 320, 120),
                "uri": "javascript:app.alert(1)",
            }
        )
        return doc.tobytes()
    finally:
        doc.close()


@asynccontextmanager
async def open_airlock_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    enable_onnx_ner: bool = True,
    enable_onnx_injection: bool = False,
    reviewer_token: str = TEST_REVIEWER_TOKEN,
    env_overrides: dict[str, str] | None = None,
) -> AsyncIterator[tuple[Any, httpx.AsyncClient, Path]]:
    """Create an isolated FastAPI AgentAirlock instance with real lifespan & temp SQLite WAL."""
    db_path = tmp_path / "airlock_test.db"
    monkeypatch.setenv("SQLITE_PATH", str(db_path))
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("ENABLED_MODULES", "airlock")
    monkeypatch.setenv("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
    monkeypatch.setenv("REVIEWER_TOKEN", reviewer_token)
    monkeypatch.setenv("ENABLE_ONNX_NER", "true" if enable_onnx_ner else "false")
    monkeypatch.setenv("ONNX_MODEL_DIR", str(NER_MODEL_DIR))
    monkeypatch.setenv("ENABLE_ONNX_INJECTION", "true" if enable_onnx_injection else "false")
    monkeypatch.setenv("INJECTION_MODEL_DIR", str(INJECTION_MODEL_DIR))
    monkeypatch.setenv("PII_VAULT_TTL_SECONDS", "900")
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "10485760")
    if env_overrides:
        for k, v in env_overrides.items():
            monkeypatch.setenv(k, v)

    from main import create_app

    app = create_app(enabled_modules="airlock")
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield app, client, db_path


async def mint_session(client: httpx.AsyncClient) -> str:
    """Mint a server-side PII Vault session via POST /v1/airlock/sessions."""
    resp = await client.post("/v1/airlock/sessions")
    assert resp.status_code == 200, f"Session mint failed: {resp.status_code} {resp.text}"
    data = resp.json()
    session_id = data.get("session_id") or resp.headers.get("X-Airlock-Session")
    assert isinstance(session_id, str) and len(session_id) >= 16
    return session_id
