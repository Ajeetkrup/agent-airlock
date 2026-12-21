from __future__ import annotations

import math
import re
from typing import Any

import pymupdf

MAX_MEDIABOX_PT = 2400.0
HYBRID_SCAN_IMAGE_COVERAGE_THRESHOLD = 0.35
HYBRID_SCAN_MIN_TEXT_CHARS = 50

_PDF_NAME_HEX_RE = re.compile(r"#([0-9A-Fa-f]{2})")
_PDF_DELIMITERS = frozenset("()<>[]{}/%")
_PDF_WHITESPACE = frozenset("\x00\t\n\x0c\r ")

_UNSAFE_PDF_NAMES = frozenset(
    {
        "javascript",
        "js",
        "launch",
        "embeddedfiles",
        "richmedia",
        "xfa",
        "submitform",
    }
)

_UNSAFE_URI_SCHEMES = (
    "javascript:",
    "vbscript:",
    "data:",
    "file:",
)


def _unescape_pdf_names(raw: str) -> str:
    """Decode #XX hex escapes strictly inside PDF name tokens."""
    return _PDF_NAME_HEX_RE.sub(lambda m: chr(int(m.group(1), 16)), raw)


def _decode_pdf_literal_string(obj_str: str, start_idx: int) -> tuple[str, int]:
    """Read a PDF literal string starting at '(' (with nested parens & backslash escapes)."""
    n = len(obj_str)
    i = start_idx + 1
    depth = 1
    chars: list[str] = []

    while i < n and depth > 0:
        ch = obj_str[i]
        if ch == "\\":
            i += 1
            if i >= n:
                break
            esc = obj_str[i]
            if esc == "n":
                chars.append("\n")
                i += 1
            elif esc == "r":
                chars.append("\r")
                i += 1
            elif esc == "t":
                chars.append("\t")
                i += 1
            elif esc == "b":
                chars.append("\b")
                i += 1
            elif esc == "f":
                chars.append("\f")
                i += 1
            elif esc in {"(", ")", "\\"}:
                chars.append(esc)
                i += 1
            elif esc == "\r":
                i += 2 if (i + 1 < n and obj_str[i + 1] == "\n") else 1
            elif esc == "\n":
                i += 1
            elif "0" <= esc <= "7":
                oct_digits = esc
                i += 1
                for _ in range(2):
                    if i < n and "0" <= obj_str[i] <= "7":
                        oct_digits += obj_str[i]
                        i += 1
                    else:
                        break
                chars.append(chr(int(oct_digits, 8)))
            else:
                chars.append(esc)
                i += 1
        elif ch == "(":
            depth += 1
            chars.append(ch)
            i += 1
        elif ch == ")":
            depth -= 1
            if depth > 0:
                chars.append(ch)
            i += 1
        else:
            chars.append(ch)
            i += 1

    return "".join(chars), i


def _decode_pdf_hex_string(obj_str: str, start_idx: int) -> tuple[str, int]:
    """Read a PDF hex string starting at single '<' until '>' and decode bytes."""
    n = len(obj_str)
    i = start_idx + 1
    hex_chars: list[str] = []
    while i < n and obj_str[i] != ">":
        ch = obj_str[i]
        if ch not in _PDF_WHITESPACE:
            hex_chars.append(ch)
        i += 1
    if i < n and obj_str[i] == ">":
        i += 1

    hex_str = "".join(hex_chars)
    if len(hex_str) % 2 == 1:
        hex_str += "0"
    try:
        raw_bytes = bytes.fromhex(hex_str)
    except ValueError:
        return "", i

    if raw_bytes.startswith(b"\xfe\xff"):
        return raw_bytes[2:].decode("utf-16-be", errors="ignore"), i
    if raw_bytes.startswith(b"\xff\xfe"):
        return raw_bytes[2:].decode("utf-16-le", errors="ignore"), i
    return raw_bytes.decode("latin-1", errors="ignore"), i


def _scan_pdf_object(obj_str: str) -> tuple[list[str], list[str], list[int]]:
    """Lex a PDF object string into (name_tokens, uri_strings, indirect_uri_xrefs).

    Literal strings (...) and hex strings <...> are NEVER scanned as PDF name tokens,
    preventing false positives on benign text/URLs like '/Title (Senior React/JS Engineer)'
    or 'https://nextjs.org/docs/js/routing', while extracting /URI values for scheme checks.
    """
    names: list[str] = []
    uris: list[str] = []
    indirect_uri_xrefs: list[int] = []

    n = len(obj_str)
    i = 0
    expect_uri_value = False

    while i < n:
        ch = obj_str[i]

        if ch in _PDF_WHITESPACE:
            i += 1
            continue

        # PDF comment: skip to end of line.
        if ch == "%":
            while i < n and obj_str[i] not in {"\n", "\r"}:
                i += 1
            continue

        # Dictionary delimiters << and >>.
        if ch == "<" and i + 1 < n and obj_str[i + 1] == "<":
            expect_uri_value = False
            i += 2
            continue
        if ch == ">" and i + 1 < n and obj_str[i + 1] == ">":
            expect_uri_value = False
            i += 2
            continue

        if ch in {"[", "]"}:
            expect_uri_value = False
            i += 1
            continue

        # PDF literal string (...).
        if ch == "(":
            decoded_str, i = _decode_pdf_literal_string(obj_str, i)
            if expect_uri_value:
                uris.append(decoded_str)
                expect_uri_value = False
            continue

        # PDF hex string <...>.
        if ch == "<":
            decoded_str, i = _decode_pdf_hex_string(obj_str, i)
            if expect_uri_value:
                uris.append(decoded_str)
                expect_uri_value = False
            continue

        # PDF name token /...
        if ch == "/":
            i += 1
            start = i
            while i < n and obj_str[i] not in _PDF_WHITESPACE and obj_str[i] not in _PDF_DELIMITERS:
                i += 1
            raw_name = obj_str[start:i]
            decoded_name = _unescape_pdf_names(raw_name)
            names.append(decoded_name)
            expect_uri_value = decoded_name.lower() == "uri"
            continue

        # Other token (number, indirect ref `N G R`, keyword).
        start = i
        while i < n and obj_str[i] not in _PDF_WHITESPACE and obj_str[i] not in _PDF_DELIMITERS:
            i += 1
        token = obj_str[start:i]
        if expect_uri_value:
            if token.isdigit():
                # Check for indirect reference `<obj> <gen> R`.
                j = i
                while j < n and obj_str[j] in _PDF_WHITESPACE:
                    j += 1
                gen_start = j
                while j < n and obj_str[j].isdigit():
                    j += 1
                if j > gen_start:
                    k = j
                    while k < n and obj_str[k] in _PDF_WHITESPACE:
                        k += 1
                    if k < n and obj_str[k] == "R" and (
                        k + 1 >= n or obj_str[k + 1] in _PDF_WHITESPACE or obj_str[k + 1] in _PDF_DELIMITERS
                    ):
                        indirect_uri_xrefs.append(int(token))
                        i = k + 1
            expect_uri_value = False

    return names, uris, indirect_uri_xrefs


def _is_unsafe_uri(uri: str) -> bool:
    """Check URI scheme case-insensitively after stripping embedded whitespace & control chars."""
    normalized = "".join(ch for ch in uri if ord(ch) > 32).lower()
    return normalized.startswith(_UNSAFE_URI_SCHEMES)


def _extract_standalone_string(obj_str: str) -> str | None:
    stripped = obj_str.strip()
    if stripped.startswith("("):
        val, _ = _decode_pdf_literal_string(stripped, 0)
        return val
    if stripped.startswith("<") and not stripped.startswith("<<"):
        val, _ = _decode_pdf_hex_string(stripped, 0)
        return val
    return None


def _check_object_str_for_unsafe_content(
    doc: pymupdf.Document,
    obj_str: str,
    context: str,
) -> None:
    if not obj_str:
        return
    names, uris, indirect_uri_xrefs = _scan_pdf_object(obj_str)
    for name in names:
        if name.lower() in _UNSAFE_PDF_NAMES:
            raise ValueError(
                f"PDF_UNSAFE_EMBEDDED_CONTENT: Blocked unsafe PDF name '/{name}' in {context}."
            )
    for uri in uris:
        if _is_unsafe_uri(uri):
            raise ValueError(
                f"PDF_UNSAFE_EMBEDDED_CONTENT: Blocked unsafe URI scheme in {context}."
            )
    for ref_xref in indirect_uri_xrefs:
        if ref_xref <= 0:
            continue
        try:
            ref_str = doc.xref_object(ref_xref, compressed=False)
        except Exception:
            continue
        resolved = _extract_standalone_string(ref_str)
        if resolved is not None and _is_unsafe_uri(resolved):
            raise ValueError(
                f"PDF_UNSAFE_EMBEDDED_CONTENT: Blocked unsafe indirect /URI scheme in {context} (xref {ref_xref})."
            )


def _check_document_security(doc: pymupdf.Document) -> None:
    if doc.is_encrypted or doc.needs_pass:
        raise ValueError(
            "PDF_ENCRYPTED: Encrypted or password-protected PDFs are rejected."
        )

    if doc.embfile_count() > 0:
        raise ValueError(
            "PDF_UNSAFE_EMBEDDED_CONTENT: PDF contains embedded file attachments."
        )

    # Scan trailer + EVERY indirect xref object via proper PDF lexical tokenization.
    try:
        trailer_str = doc.xref_object(-1, compressed=False)
    except Exception:
        trailer_str = ""
    _check_object_str_for_unsafe_content(doc, trailer_str, "PDF trailer")

    xref_len = doc.xref_length()
    for xref in range(1, xref_len):
        try:
            obj_str = doc.xref_object(xref, compressed=False)
        except Exception:
            continue
        _check_object_str_for_unsafe_content(doc, obj_str, f"PDF xref {xref}")


def _check_page_annotations_and_extract_widgets(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    page_index: int,
) -> tuple[list[dict[str, Any]], int]:
    for annot in page.annots() or ():
        annot_type = getattr(annot, "type", (None, ""))
        if annot_type[0] == pymupdf.PDF_ANNOT_FILE_ATTACHMENT or annot_type[1] == "FileAttachment":
            raise ValueError(
                f"PDF_UNSAFE_EMBEDDED_CONTENT: Page {page_index} contains a FileAttachment annotation."
            )
        annot_xref = getattr(annot, "xref", 0)
        if annot_xref > 0:
            try:
                _check_object_str_for_unsafe_content(
                    doc,
                    doc.xref_object(annot_xref, compressed=False),
                    f"page {page_index} annotation xref {annot_xref}",
                )
            except ValueError:
                raise
            except Exception:
                pass

    widget_lines: list[dict[str, Any]] = []
    widgets_scanned = 0
    script_attrs = (
        "script",
        "script_blur",
        "script_calc",
        "script_change",
        "script_focus",
        "script_format",
        "script_stroke",
        "script_validate",
    )

    for widget in page.widgets() or ():
        widgets_scanned += 1
        for attr in script_attrs:
            if getattr(widget, attr, None):
                raise ValueError(
                    f"PDF_UNSAFE_EMBEDDED_CONTENT: Page {page_index} widget contains embedded JavaScript ({attr})."
                )
        widget_xref = getattr(widget, "xref", 0)
        if widget_xref > 0:
            try:
                _check_object_str_for_unsafe_content(
                    doc,
                    doc.xref_object(widget_xref, compressed=False),
                    f"page {page_index} widget xref {widget_xref}",
                )
            except ValueError:
                raise
            except Exception:
                pass

        raw_val = getattr(widget, "field_value", None)
        if isinstance(raw_val, str) and raw_val.strip():
            rect = widget.rect
            bbox = [
                round(float(rect.x0), 2),
                round(float(rect.y0), 2),
                round(float(rect.x1), 2),
                round(float(rect.y1), 2),
            ]
            widget_lines.append(
                {
                    "text": raw_val,
                    "spans": [
                        {
                            "char_start": 0,
                            "char_end": len(raw_val),
                            "bbox": bbox,
                        }
                    ],
                    "source": "widget",
                    "field_name": str(getattr(widget, "field_name", "") or ""),
                }
            )

    return widget_lines, widgets_scanned


def _reconstruct_visual_lines(page: pymupdf.Page) -> list[dict[str, Any]]:
    raw_dict = page.get_text("dict")
    raw_spans: list[tuple[float, float, float, float, str, float]] = []

    for block in raw_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = span.get("text", "")
                if not text:
                    continue
                bbox = span.get("bbox", (0.0, 0.0, 0.0, 0.0))
                x0, y0, x1, y1 = (
                    float(bbox[0]),
                    float(bbox[1]),
                    float(bbox[2]),
                    float(bbox[3]),
                )
                size = float(span.get("size", 10.0) or 10.0)
                raw_spans.append((x0, y0, x1, y1, text, size))

    if not raw_spans:
        return []

    raw_spans.sort(key=lambda s: ((s[1] + s[3]) * 0.5, s[0]))

    groups: list[list[tuple[float, float, float, float, str, float]]] = []
    group_y_mids: list[float] = []
    group_heights: list[float] = []

    for span in raw_spans:
        _, y0, _, y1, _, size = span
        y_mid = (y0 + y1) * 0.5
        height = max(y1 - y0, size, 4.0)

        if groups:
            tol = max(3.0, 0.45 * min(height, group_heights[-1]))
            if abs(y_mid - group_y_mids[-1]) <= tol:
                groups[-1].append(span)
                n = len(groups[-1])
                group_y_mids[-1] = ((group_y_mids[-1] * (n - 1)) + y_mid) / n
                group_heights[-1] = min(group_heights[-1], height)
                continue

        groups.append([span])
        group_y_mids.append(y_mid)
        group_heights.append(height)

    lines_out: list[dict[str, Any]] = []
    for group in groups:
        group.sort(key=lambda s: (s[0], s[1]))
        parts: list[str] = []
        spans_meta: list[dict[str, Any]] = []
        cursor = 0
        prev_x1: float | None = None
        prev_text = ""

        for x0, y0, x1, y1, text, size in group:
            if prev_x1 is not None:
                gap = x0 - prev_x1
                char_w = max(3.5, size * 0.5)
                already_spaced = prev_text.endswith((" ", "\t")) or text.startswith((" ", "\t"))
                hyphen_digit_join = (
                    prev_text.endswith("-")
                    and len(text) > 0
                    and text[0].isdigit()
                    and gap <= char_w * 1.25
                )
                if not already_spaced and not hyphen_digit_join and gap > max(1.8, char_w * 0.35):
                    parts.append(" ")
                    cursor += 1

            start = cursor
            parts.append(text)
            cursor += len(text)
            spans_meta.append(
                {
                    "char_start": start,
                    "char_end": cursor,
                    "bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                }
            )
            prev_x1 = x1
            prev_text = text

        reconstructed = "".join(parts)
        if reconstructed.strip():
            lines_out.append({"text": reconstructed, "spans": spans_meta})

    return lines_out


def _max_raster_image_coverage(page: pymupdf.Page) -> float:
    page_rect = page.rect
    page_area = float(page_rect.width) * float(page_rect.height)
    if page_area <= 0.0:
        return 0.0

    seen_rects: set[tuple[float, float, float, float]] = set()
    max_single_coverage = 0.0
    total_area = 0.0

    def _record_rect(rect: pymupdf.Rect) -> None:
        nonlocal max_single_coverage, total_area
        clipped = rect & page_rect
        if clipped.is_empty or clipped.width <= 0 or clipped.height <= 0:
            return
        key = (
            round(float(clipped.x0), 1),
            round(float(clipped.y0), 1),
            round(float(clipped.x1), 1),
            round(float(clipped.y1), 1),
        )
        if key in seen_rects:
            return
        seen_rects.add(key)
        area = float(clipped.width) * float(clipped.height)
        cov = area / page_area
        if cov > max_single_coverage:
            max_single_coverage = cov
        total_area += area

    for info in page.get_image_info(xrefs=True) or ():
        bbox = info.get("bbox")
        if bbox and len(bbox) == 4:
            _record_rect(pymupdf.Rect(*bbox))

    for img in page.get_images(full=True) or ():
        xref = img[0]
        try:
            for rect in page.get_image_rects(xref):
                _record_rect(rect)
        except Exception:
            continue

    combined_coverage = min(1.0, total_area / page_area)
    return max(max_single_coverage, combined_coverage)


def extract_lines_and_check_scan(pdf_bytes: bytes, max_pages: int = 25) -> dict[str, Any]:
    """Extract visual lines + span bboxes per page and fail closed on unsafe/scanned PDFs."""
    if not pdf_bytes:
        raise ValueError("PDF_INVALID: Empty PDF payload.")

    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"PDF_INVALID: Unable to parse PDF document: {exc}") from exc

    try:
        _check_document_security(doc)

        page_count = len(doc)
        if page_count == 0:
            raise ValueError("PDF_INVALID: PDF contains zero pages.")
        if page_count > max_pages:
            raise ValueError(
                f"PDF_TOO_MANY_PAGES: PDF has {page_count} pages, exceeding the {max_pages}-page cap."
            )

        pages_out: list[dict[str, Any]] = []
        for page_index in range(page_count):
            page = doc[page_index]
            width = float(page.rect.width)
            height = float(page.rect.height)
            mb_width = float(page.mediabox.width)
            mb_height = float(page.mediabox.height)
            if (
                width > MAX_MEDIABOX_PT
                or height > MAX_MEDIABOX_PT
                or mb_width > MAX_MEDIABOX_PT
                or mb_height > MAX_MEDIABOX_PT
            ):
                raise ValueError(
                    f"PDF_MEDIABOX_OVERSIZED: Page {page_index} MediaBox ({mb_width:.1f}x{mb_height:.1f} pt) "
                    f"or rect ({width:.1f}x{height:.1f} pt) exceeds {MAX_MEDIABOX_PT:.0f} pt limit."
                )

            widget_lines, widgets_scanned = _check_page_annotations_and_extract_widgets(
                doc, page, page_index
            )
            text_lines = _reconstruct_visual_lines(page)
            all_lines = text_lines + widget_lines

            extracted_text_len = sum(len(line["text"].strip()) for line in all_lines)
            raster_coverage = _max_raster_image_coverage(page)
            if (
                raster_coverage > HYBRID_SCAN_IMAGE_COVERAGE_THRESHOLD
                and extracted_text_len < HYBRID_SCAN_MIN_TEXT_CHARS
            ):
                raise ValueError(
                    f"PDF_HYBRID_SCAN_BLOCKED: Page {page_index} contains a raster image covering "
                    f"{raster_coverage * 100:.1f}% of the page with only {extracted_text_len} extracted text characters."
                )

            pages_out.append(
                {
                    "page_index": page_index,
                    "width": round(width, 2),
                    "height": round(height, 2),
                    "lines": all_lines,
                    "widgets_scanned": widgets_scanned,
                }
            )

        return {
            "pages": pages_out,
            "page_count": page_count,
        }
    finally:
        doc.close()


def render_redacted_single_page(
    pdf_bytes: bytes,
    page_index: int,
    redaction_bboxes: list[list[float]],
    max_dpi: int = 120,
    max_pixels: int = 4_000_000,
) -> bytes:
    """Apply black redaction boxes to a single page and render a pixel-capped PNG."""
    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"PDF_INVALID: Unable to parse PDF document: {exc}") from exc

    try:
        _check_document_security(doc)

        if page_index < 0 or page_index >= len(doc):
            raise ValueError(
                f"PDF_INVALID_PAGE_INDEX: page_index {page_index} out of range for {len(doc)}-page PDF."
            )

        page = doc[page_index]
        redaction_rects: list[pymupdf.Rect] = []
        for bbox in redaction_bboxes:
            if len(bbox) != 4:
                continue
            r = pymupdf.Rect(
                max(0.0, float(bbox[0]) - 1.0),
                max(0.0, float(bbox[1]) - 1.0),
                min(float(page.rect.width), float(bbox[2]) + 1.0),
                min(float(page.rect.height), float(bbox[3]) + 1.0),
            )
            if not r.is_empty and r.width > 0 and r.height > 0:
                redaction_rects.append(r)
                page.add_redact_annot(r, fill=(0, 0, 0))

        if redaction_rects:
            for widget in page.widgets() or ():
                w_rect = widget.rect
                if any(not (w_rect & r).is_empty for r in redaction_rects):
                    try:
                        widget.field_value = ""
                        widget.update()
                    except Exception:
                        pass

        page.apply_redactions()

        for r in redaction_rects:
            page.draw_rect(r, color=(0, 0, 0), fill=(0, 0, 0), overlay=True)

        base_w = max(1.0, float(page.rect.width))
        base_h = max(1.0, float(page.rect.height))
        dpi_scale = float(max_dpi) / 72.0
        if base_w * base_h * dpi_scale * dpi_scale > float(max_pixels):
            pixel_scale = math.sqrt(float(max_pixels) / (base_w * base_h))
            scale = min(dpi_scale, pixel_scale)
        else:
            scale = dpi_scale

        scale = max(scale, 0.1)
        mat = pymupdf.Matrix(scale, scale)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        return pix.tobytes("png")
    finally:
        doc.close()


_PACK_PRESET_COPY: dict[str, dict[str, str]] = {
    "clinical": {
        "title": "Clinical Trial Case Report & PHI Intake Dossier",
        "line1": "Principal Investigator: Dr. Elena Vance at Northstar Health",
        "line2": "Site Coordinator: Dr. Aaron Patel at Pacific Oncology Institute",
        "contact": "Email: elena.vance@northstar-health.example | Phone: (415) 555-0194",
        "domain_id": "Patient Record: MRN-84729104 | Provider NPI: 1234567893",
        "ssn_prefix": "Subject SSN: ",
        "iban": "Trial Stipend IBAN: DE89370400440532013000",
        "p2_title": "Page 2 - Clinical Adverse Event Follow-Up",
        "p2_line1": "Medical Monitor: Dr. Hannah Brooks at Helix Biopharma",
        "p2_line2": "Safety Desk Contact: hannah.brooks@helix-bio.example",
        "p2_line3": "Study Arm: COHORT-B | eCRF Reimbursement Amount: 12500.00 USD",
        "overflow_title": "Clinical Trial Bulk eCRF Export",
        "scan_watermark": "CONFIDENTIAL SCAN",
    },
    "fintech": {
        "title": "FinTech Wire & Treasury Settlement Dossier",
        "line1": "Treasury Approver: Marcus Sterling at Meridian Capital Partners",
        "line2": "Clearing Officer: Sophia Chen at Apex Clearing Systems",
        "contact": "Contact Email: marcus.sterling@meridiancap.example | Phone: (212) 555-0148",
        "domain_id": "Vendor Reference: VEND-102 | Wire Batch: BATCH-2026-8812",
        "ssn_prefix": "Signatory SSN: ",
        "iban": "Settlement IBAN: DE89370400440532013000",
        "p2_title": "Page 2 - Secondary Wire Settlement Addendum",
        "p2_line1": "Authorized Signatory: Priya Patel at Apex Treasury Group",
        "p2_line2": "Counterparty Contact: priya.patel@apextreasury.example",
        "p2_line3": "Reference ID: WIRE-2026-00941 | Proposed Settlement Amount: 18500.00 USD",
        "overflow_title": "FinTech Bulk Wire Ledger Statement",
        "scan_watermark": "CONFIDENTIAL SCAN",
    },
    "sql": {
        "title": "Enterprise SQL Analytics & Governance Dossier",
        "line1": "Data Steward: Priya Patel at Apex Analytics Group",
        "line2": "Audit Reviewer: Daniel Mercer at Summit Financial Labs",
        "contact": "Contact Email: priya.patel@apex-analytics.example | Phone: (312) 555-0182",
        "domain_id": "Cost Center: CC-4401 | Warehouse Role: ANALYTICS_READONLY",
        "ssn_prefix": "Steward SSN: ",
        "iban": "Clearing Account IBAN: DE89370400440532013000",
        "p2_title": "Page 2 - Warehouse Access & Cost Allocation",
        "p2_line1": "Analytics Director: Clara Diaz at Meridian Data Corp",
        "p2_line2": "Governance Contact: clara.diaz@meridiandata.example",
        "p2_line3": "Report ID: RPT-2026-409 | Quarterly Allocation Amount: 14200.00 USD",
        "overflow_title": "SQL Analytics Bulk Audit Export",
        "scan_watermark": "CONFIDENTIAL SCAN",
    },
    "ops": {
        "title": "Production Incident & Runbook Escalation Dossier",
        "line1": "Incident Commander: Jordan Reyes at CloudForge Systems",
        "line2": "Release Lead: Naomi Lin at Vector Infrastructure",
        "contact": "Pager Email: jordan.reyes@cloudforge.example | Phone: (206) 555-0167",
        "domain_id": "Incident Ticket: INC-94821 | Cluster Region: US-WEST-2",
        "ssn_prefix": "On-Call SSN: ",
        "iban": "Emergency Vendor IBAN: DE89370400440532013000",
        "p2_title": "Page 2 - Postmortem Remediation Addendum",
        "p2_line1": "Engineering Manager: Devon Brooks at Harbor Cloud Ops",
        "p2_line2": "Escalation Contact: devon.brooks@harborops.example",
        "p2_line3": "Postmortem ID: PM-2026-118 | Cloud Credit Adjustment: 9500.00 USD",
        "overflow_title": "Ops Incident Telemetry Dump",
        "scan_watermark": "CONFIDENTIAL SCAN",
    },
}


def generate_preset_pdf(preset_id: str, pack_id: str = "fintech") -> bytes:
    """Generate deterministic pack-aware built-in PDF presets purely via PyMuPDF."""
    copy = _PACK_PRESET_COPY.get(pack_id, _PACK_PRESET_COPY["fintech"])
    doc = pymupdf.open()
    try:
        if preset_id == "split_span_pii":
            p0 = doc.new_page(width=612, height=792)
            p0.insert_text((72, 72), copy["title"], fontname="helv", fontsize=15)
            p0.insert_text((72, 108), copy["line1"], fontname="helv", fontsize=11)
            p0.insert_text((72, 130), copy["line2"], fontname="helv", fontsize=11)
            p0.insert_text((72, 152), copy["contact"], fontname="helv", fontsize=11)
            p0.insert_text((72, 174), copy["domain_id"], fontname="helv", fontsize=11)

            # Deliberately write SSN across 3 separate PDF text spans on the exact same baseline
            # (alternating visually-identical RGB colors so PyMuPDF preserves 3 distinct spans).
            y_ssn = 198.0
            x = 72.0
            for chunk, color in (
                (copy["ssn_prefix"], (0.0, 0.0, 0.0)),
                ("123-", (0.02, 0.02, 0.02)),
                ("45-", (0.0, 0.0, 0.0)),
                ("6789", (0.02, 0.02, 0.02)),
            ):
                p0.insert_text((x, y_ssn), chunk, fontname="helv", fontsize=11, color=color)
                x += pymupdf.get_text_length(chunk, fontname="helv", fontsize=11)

            p0.insert_text((72, 222), copy["iban"], fontname="helv", fontsize=11)
            p0.insert_text(
                (72, 254),
                "Compliance Summary: This document is routed through AgentAirlock Ingress before",
                fontname="helv",
                fontsize=10,
            )
            p0.insert_text(
                (72, 270),
                "reaching any downstream model or MCP tool. All detected PII spans are tokenized",
                fontname="helv",
                fontsize=10,
            )
            p0.insert_text(
                (72, 286),
                "and permanently burned out of the preview raster inside an isolated PDF worker.",
                fontname="helv",
                fontsize=10,
            )

            p1 = doc.new_page(width=612, height=792)
            p1.insert_text((72, 72), copy["p2_title"], fontname="helv", fontsize=14)
            p1.insert_text((72, 108), copy["p2_line1"], fontname="helv", fontsize=11)
            p1.insert_text((72, 130), copy["p2_line2"], fontname="helv", fontsize=11)
            p1.insert_text((72, 152), copy["p2_line3"], fontname="helv", fontsize=11)
            return doc.tobytes()

        if preset_id == "overflow_26_pages":
            for idx in range(26):
                page = doc.new_page(width=612, height=792)
                page.insert_text(
                    (72, 72),
                    f"{copy['overflow_title']} - Page {idx + 1} of 26",
                    fontname="helv",
                    fontsize=12,
                )
                page.insert_text(
                    (72, 100),
                    "This synthetic PDF intentionally exceeds the 25-page bulkhead limit to verify HTTP 413 rejection.",
                    fontname="helv",
                    fontsize=10,
                )
            return doc.tobytes()

        if preset_id == "hybrid_raster_scan":
            page = doc.new_page(width=612, height=792)
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 400, 500), False)
            pix.clear_with(230)
            page.insert_image(pymupdf.Rect(50, 80, 562, 710), pixmap=pix)
            page.insert_text(
                (180, 50),
                copy["scan_watermark"],
                fontname="helv",
                fontsize=14,
            )
            return doc.tobytes()

        raise ValueError(f"UNKNOWN_PDF_PRESET: Unknown preset_id '{preset_id}'.")
    finally:
        doc.close()
