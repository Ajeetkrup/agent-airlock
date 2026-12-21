from __future__ import annotations

import base64
import hashlib
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from core.bulkheads import BulkheadRuntime, PdfPoolUnavailableError
from core.pii_vault import PiiVaultProtocol
from modules.airlock.injection_detector import (
    ContentInjectionResult,
    HybridContentInjectionDetector,
)
from modules.airlock.pii_detector import (
    HybridPiiDetector,
    align_escaped_entities_to_raw,
)

_MAX_CACHED_PDF_DOCS = 16
_MAX_CACHED_PDF_BYTES = 32 * 1024 * 1024  # 32 MiB hard cap (R2-M4)


class PdfIngressError(Exception):
    """Structured error raised by PDF ingress with explicit HTTP status and error code."""

    def __init__(self, status_code: int, error_code: str, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.error_code = error_code
        self.detail = detail


@dataclass(slots=True)
class _CachedPdfDoc:
    pdf_bytes: bytes
    byte_size: int
    expires_at: float
    page_count: int
    masked_text: str
    escaped_literal_tokens: int
    spans: list[dict[str, Any]]
    page_redaction_bboxes: dict[int, list[list[float]]]
    widgets_scanned: int
    detectors_active: list[str]
    pack_id: str
    tainted: bool
    taint: dict[str, Any] | None = None


class _PdfIngressCache:
    """Bounded in-memory LRU cache scoped by (session_id, pack_id, pdf_cache_id) with byte & TTL caps."""

    def __init__(
        self,
        max_docs: int = _MAX_CACHED_PDF_DOCS,
        max_total_bytes: int = _MAX_CACHED_PDF_BYTES,
    ) -> None:
        self._max_docs = max(1, max_docs)
        self._max_total_bytes = max(1, max_total_bytes)
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, str, str], _CachedPdfDoc] = OrderedDict()
        self._total_bytes: int = 0

    def _prune_expired_locked(self, now: float) -> None:
        expired_keys = [
            key for key, entry in self._entries.items() if now >= entry.expires_at
        ]
        for key in expired_keys:
            removed = self._entries.pop(key, None)
            if removed is not None:
                self._total_bytes = max(0, self._total_bytes - removed.byte_size)

    def put(
        self,
        session_id: str,
        pack_id: str,
        pdf_cache_id: str,
        doc: _CachedPdfDoc,
    ) -> bool:
        if doc.byte_size > self._max_total_bytes:
            return False
        key = (session_id, pack_id, pdf_cache_id)
        now = time.monotonic()
        with self._lock:
            self._prune_expired_locked(now)
            existing = self._entries.pop(key, None)
            if existing is not None:
                self._total_bytes = max(0, self._total_bytes - existing.byte_size)

            self._entries[key] = doc
            self._entries.move_to_end(key)
            self._total_bytes += doc.byte_size

            while (
                len(self._entries) > self._max_docs
                or self._total_bytes > self._max_total_bytes
            ):
                _, evicted = self._entries.popitem(last=False)
                self._total_bytes = max(0, self._total_bytes - evicted.byte_size)
            return True

    def get(
        self,
        session_id: str,
        pack_id: str,
        pdf_cache_id: str,
        *,
        vault: PiiVaultProtocol | None = None,
    ) -> _CachedPdfDoc | None:
        if vault is not None and not vault.has_session(session_id):
            self.evict_session(session_id)
            return None

        key = (session_id, pack_id, pdf_cache_id)
        now = time.monotonic()
        with self._lock:
            self._prune_expired_locked(now)
            entry = self._entries.get(key)
            if entry is None:
                return None
            if now >= entry.expires_at:
                removed = self._entries.pop(key, None)
                if removed is not None:
                    self._total_bytes = max(0, self._total_bytes - removed.byte_size)
                return None
            self._entries.move_to_end(key)
            return entry

    def evict_session(self, session_id: str) -> int:
        """Immediately purge all cached raw PDFs belonging to session_id from RAM."""
        if not session_id:
            return 0
        with self._lock:
            matching = [key for key in self._entries if key[0] == session_id]
            for key in matching:
                removed = self._entries.pop(key, None)
                if removed is not None:
                    self._total_bytes = max(0, self._total_bytes - removed.byte_size)
            return len(matching)

    def update_taint(
        self,
        session_id: str,
        pack_id: str,
        pdf_cache_id: str,
        *,
        tainted: bool,
        taint: dict[str, Any],
    ) -> None:
        key = (session_id, pack_id, pdf_cache_id)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                entry.tainted = bool(tainted)
                entry.taint = dict(taint)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0

    def stats(self) -> tuple[int, int]:
        with self._lock:
            self._prune_expired_locked(time.monotonic())
            return len(self._entries), self._total_bytes


_PDF_CACHE = _PdfIngressCache(
    max_docs=_MAX_CACHED_PDF_DOCS,
    max_total_bytes=_MAX_CACHED_PDF_BYTES,
)


def evict_cached_pdfs_for_session(session_id: str) -> int:
    """Vault eviction callback purging cached raw PDF bytes when a session expires or rotates."""
    return _PDF_CACHE.evict_session(session_id)


def clear_pdf_cache() -> None:
    """Clear all cached PDF entries (intended for shutdown / deterministic testing)."""
    _PDF_CACHE.clear()


def update_cached_pdf_taint(
    session_id: str,
    pack_id: str,
    pdf_cache_id: str,
    *,
    tainted: bool,
    taint: dict[str, Any],
) -> None:
    """Persist computed taint provenance onto a cached PDF entry for subsequent render_only turns."""
    _PDF_CACHE.update_taint(session_id, pack_id, pdf_cache_id, tainted=tainted, taint=taint)


def _map_worker_value_error(exc: ValueError) -> PdfIngressError:
    msg = str(exc)
    if msg.startswith("PDF_TOO_MANY_PAGES:"):
        return PdfIngressError(413, "PDF_TOO_MANY_PAGES", msg)
    if msg.startswith("PDF_MEDIABOX_OVERSIZED:"):
        return PdfIngressError(413, "PDF_MEDIABOX_OVERSIZED", msg)
    if msg.startswith("PDF_ENCRYPTED:"):
        return PdfIngressError(422, "PDF_ENCRYPTED", msg)
    if msg.startswith("PDF_HYBRID_SCAN_BLOCKED:"):
        return PdfIngressError(422, "PDF_HYBRID_SCAN_BLOCKED", msg)
    if msg.startswith("PDF_UNSAFE_EMBEDDED_CONTENT:"):
        return PdfIngressError(422, "PDF_UNSAFE_EMBEDDED_CONTENT", msg)
    if msg.startswith("PDF_INVALID_PAGE_INDEX:"):
        return PdfIngressError(422, "PDF_INVALID_PAGE_INDEX", msg)
    if msg.startswith("UNKNOWN_PDF_PRESET:"):
        return PdfIngressError(404, "UNKNOWN_PDF_PRESET", msg)
    if msg.startswith("PDF_INVALID:"):
        return PdfIngressError(422, "PDF_INVALID", msg)
    return PdfIngressError(422, "PDF_PROCESSING_ERROR", msg)


def _mask_extracted_pdf_pages(
    extracted: dict[str, Any],
    detector: HybridPiiDetector,
    vault: PiiVaultProtocol,
    session_id: str,
    suppressed_types: set[str],
    content_detector: HybridContentInjectionDetector | None = None,
    pack_tools: list[dict[str, Any]] | None = None,
    content_threshold: float = 0.50,
) -> dict[str, Any]:
    masked_page_texts: list[str] = []
    raw_page_texts: list[str] = []
    spans_out: list[dict[str, Any]] = []
    page_redaction_bboxes: dict[int, list[list[float]]] = {}
    total_escaped = 0
    total_widgets_scanned = 0
    global_offset = 0

    for page_meta in extracted.get("pages", []):
        p_idx = int(page_meta["page_index"])
        total_widgets_scanned += int(page_meta.get("widgets_scanned", 0))
        page_bboxes: list[list[float]] = []
        seen_page_bboxes: set[tuple[float, float, float, float]] = set()
        masked_lines: list[str] = []
        raw_lines: list[str] = []

        for line in page_meta.get("lines", []):
            raw_line = str(line.get("text", ""))
            raw_lines.append(raw_line)
            line_spans = line.get("spans") or []

            mask_res = detector.mask_text(
                raw_line,
                vault=vault,
                session_id=session_id,
                suppressed_types=suppressed_types,
            )
            total_escaped += mask_res.escaped_literal_tokens
            masked_lines.append(mask_res.masked_text)

            aligned_entities = align_escaped_entities_to_raw(raw_line, mask_res.entities)
            for ent, aligned in zip(mask_res.entities, aligned_entities, strict=True):
                ent_bboxes = detector.map_spans_to_bboxes(line_spans, [aligned])
                for b in ent_bboxes:
                    b_key = (b[0], b[1], b[2], b[3])
                    if b_key not in seen_page_bboxes:
                        seen_page_bboxes.add(b_key)
                        page_bboxes.append(b)

                spans_out.append(
                    {
                        "entity_type": ent.entity_type,
                        "start": global_offset + aligned.start,
                        "end": global_offset + aligned.end,
                        "token": ent.token or "",
                        "detector": ent.detector,
                        "score": round(float(ent.confidence), 4),
                        "suppressed": ent.suppressed,
                        "source": "pdf",
                        "page_index": p_idx,
                        "bboxes": ent_bboxes,
                    }
                )

            global_offset += len(raw_line) + 1

        page_redaction_bboxes[p_idx] = page_bboxes
        masked_page_texts.append("\n".join(masked_lines))
        raw_page_texts.append("\n".join(raw_lines))
        global_offset += 1

    content_result: ContentInjectionResult | None = None
    if content_detector is not None:
        raw_doc_text = "\n\n".join(raw_page_texts)
        content_result = content_detector.analyze(
            raw_doc_text,
            pack_tools=pack_tools,
            threshold=content_threshold,
        )

    return {
        "masked_text": "\n\n".join(masked_page_texts),
        "escaped_literal_tokens": total_escaped,
        "spans": spans_out,
        "page_redaction_bboxes": page_redaction_bboxes,
        "widgets_scanned": total_widgets_scanned,
        "detectors_active": detector.active_detectors,
        "content_result": content_result,
    }


async def render_cached_pdf_page(
    *,
    session_id: str,
    pack_id: str,
    pdf_cache_id: str,
    page_index: int,
    bulkheads: BulkheadRuntime,
    vault: PiiVaultProtocol | None = None,
) -> dict[str, Any] | None:
    """Fast page-turn path: render ONLY Step 3 single-page black-box PNG from bounded LRU cache."""
    entry = _PDF_CACHE.get(session_id, pack_id, pdf_cache_id, vault=vault)
    if entry is None:
        return None

    if page_index < 0 or page_index >= entry.page_count:
        raise PdfIngressError(
            422,
            "PDF_INVALID_PAGE_INDEX",
            f"Requested page_index {page_index} is out of range for {entry.page_count}-page PDF.",
        )

    from modules.airlock import pdf_worker

    target_bboxes = entry.page_redaction_bboxes.get(page_index, [])
    try:
        png_bytes = await bulkheads.run_in_pdf_pool(
            pdf_worker.render_redacted_single_page,
            entry.pdf_bytes,
            page_index,
            target_bboxes,
            120,
            4_000_000,
        )
    except ValueError as exc:
        raise _map_worker_value_error(exc) from exc
    except PdfPoolUnavailableError as exc:
        raise PdfIngressError(503, "PDF_POOL_UNAVAILABLE", str(exc)) from exc
    except TimeoutError as exc:
        raise PdfIngressError(503, "PDF_POOL_TIMEOUT", "PDF redaction rendering timed out.") from exc

    redacted_png_b64 = base64.b64encode(png_bytes).decode("ascii")
    return {
        "masked_text": entry.masked_text,
        "escaped_literal_tokens": entry.escaped_literal_tokens,
        "spans": entry.spans,
        "detectors_active": entry.detectors_active,
        "pdf_cache_id": pdf_cache_id,
        "cached_render": True,
        "tainted": entry.tainted,
        "taint": dict(entry.taint) if entry.taint is not None else None,
        "pdf": {
            "page_count": entry.page_count,
            "rendered_page_index": page_index,
            "redacted_png_base64": redacted_png_b64,
            "redacted_bbox_count": len(target_bboxes),
            "widgets_scanned": entry.widgets_scanned,
            "pdf_cache_id": pdf_cache_id,
        },
    }


async def process_pdf_ingress(
    *,
    pdf_bytes: bytes | None,
    pdf_preset: str | None,
    page_index: int,
    session_id: str,
    suppressed_types: set[str],
    bulkheads: BulkheadRuntime,
    detector: HybridPiiDetector,
    vault: PiiVaultProtocol,
    pack_id: str = "fintech",
    tainted: bool = True,
    max_pages: int = 25,
    content_detector: HybridContentInjectionDetector | None = None,
    pack_tools: list[dict[str, Any]] | None = None,
    content_threshold: float = 0.50,
) -> dict[str, Any]:
    """Two-step isolated PDF ingress: extract/scan-check -> CPU PII mask -> single-page black-box PNG."""
    from modules.airlock import pdf_worker

    resolved_bytes = pdf_bytes
    if resolved_bytes is None:
        if not pdf_preset:
            raise PdfIngressError(400, "MISSING_PDF_INPUT", "Provide either PDF bytes or pdf_preset.")
        try:
            resolved_bytes = await bulkheads.run_in_pdf_pool(
                pdf_worker.generate_preset_pdf,
                pdf_preset,
                pack_id,
            )
        except ValueError as exc:
            raise _map_worker_value_error(exc) from exc
        except PdfPoolUnavailableError as exc:
            raise PdfIngressError(503, "PDF_POOL_UNAVAILABLE", str(exc)) from exc
        except TimeoutError as exc:
            raise PdfIngressError(503, "PDF_POOL_TIMEOUT", "PDF worker timed out generating preset.") from exc

    pdf_cache_id = hashlib.sha256(resolved_bytes).hexdigest()[:24]

    # Step 1: Isolated spawn PDF worker line extraction & hybrid-scan / security checks.
    try:
        extracted = await bulkheads.run_in_pdf_pool(
            pdf_worker.extract_lines_and_check_scan,
            resolved_bytes,
            max_pages,
        )
    except ValueError as exc:
        raise _map_worker_value_error(exc) from exc
    except PdfPoolUnavailableError as exc:
        raise PdfIngressError(503, "PDF_POOL_UNAVAILABLE", str(exc)) from exc
    except TimeoutError as exc:
        raise PdfIngressError(503, "PDF_POOL_TIMEOUT", "PDF extraction timed out.") from exc

    page_count = int(extracted["page_count"])
    if page_index < 0 or page_index >= page_count:
        raise PdfIngressError(
            422,
            "PDF_INVALID_PAGE_INDEX",
            f"Requested page_index {page_index} is out of range for {page_count}-page PDF.",
        )

    # Step 2: CPU Thread Pool hybrid PII detection + content injection scan + span-to-bbox mapping.
    masked_info = await bulkheads.run_in_cpu_pool(
        _mask_extracted_pdf_pages,
        extracted,
        detector,
        vault,
        session_id,
        suppressed_types,
        content_detector,
        pack_tools,
        content_threshold,
    )

    # Bind cache TTL strictly to the live vault session's remaining TTL (R2-M4).
    remaining_ttl = (
        vault.session_remaining_ttl(session_id)
        if hasattr(vault, "session_remaining_ttl")
        else None
    )
    ttl_seconds = (
        float(remaining_ttl)
        if remaining_ttl is not None and remaining_ttl > 0
        else float(getattr(vault, "ttl_seconds", 900))
    )

    _PDF_CACHE.put(
        session_id,
        pack_id,
        pdf_cache_id,
        _CachedPdfDoc(
            pdf_bytes=resolved_bytes,
            byte_size=len(resolved_bytes),
            expires_at=time.monotonic() + ttl_seconds,
            page_count=page_count,
            masked_text=masked_info["masked_text"],
            escaped_literal_tokens=masked_info["escaped_literal_tokens"],
            spans=masked_info["spans"],
            page_redaction_bboxes=masked_info["page_redaction_bboxes"],
            widgets_scanned=masked_info["widgets_scanned"],
            detectors_active=masked_info["detectors_active"],
            pack_id=pack_id,
            tainted=tainted,
        ),
    )

    # Step 3: Isolated spawn PDF worker single-page burned black-box redaction PNG (<= 120 DPI).
    target_bboxes: list[list[float]] = masked_info["page_redaction_bboxes"].get(page_index, [])
    try:
        png_bytes = await bulkheads.run_in_pdf_pool(
            pdf_worker.render_redacted_single_page,
            resolved_bytes,
            page_index,
            target_bboxes,
            120,
            4_000_000,
        )
    except ValueError as exc:
        raise _map_worker_value_error(exc) from exc
    except PdfPoolUnavailableError as exc:
        raise PdfIngressError(503, "PDF_POOL_UNAVAILABLE", str(exc)) from exc
    except TimeoutError as exc:
        raise PdfIngressError(503, "PDF_POOL_TIMEOUT", "PDF redaction rendering timed out.") from exc

    redacted_png_b64 = base64.b64encode(png_bytes).decode("ascii")

    return {
        "masked_text": masked_info["masked_text"],
        "escaped_literal_tokens": masked_info["escaped_literal_tokens"],
        "spans": masked_info["spans"],
        "detectors_active": masked_info["detectors_active"],
        "pdf_cache_id": pdf_cache_id,
        "cached_render": False,
        "tainted": tainted,
        "content_result": masked_info.get("content_result"),
        "pdf": {
            "page_count": page_count,
            "rendered_page_index": page_index,
            "redacted_png_base64": redacted_png_b64,
            "redacted_bbox_count": len(target_bboxes),
            "widgets_scanned": masked_info["widgets_scanned"],
            "pdf_cache_id": pdf_cache_id,
        },
    }
