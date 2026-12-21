"use client";

import { useRef, useState } from "react";
import Image from "next/image";
import { ChevronLeft, ChevronRight, FileText, ScanLine, Upload } from "lucide-react";
import { Button, Disclosure } from "../shared/Controls";
import {
  AirlockApiError,
  runIngressJson,
  runIngressPdfUpload,
  toAirlockApiError,
} from "@/lib/api-client";
import { DEFAULT_PDF_PRESETS, privateFieldName } from "@/lib/pack-meta";
import type {
  IngressResponse,
  PackConfig,
  PackId,
  PiiSpan,
  TaintReason,
} from "@/lib/types";
import { ErrorBanner } from "@/components/shared/ErrorBanner";
import { DetectorBadge } from "@/components/shared/StatusPill";
import { TaintProvenance } from "@/components/shared/TaintProvenance";

interface PdfRedactorProps {
  packId: PackId;
  pack: PackConfig | null;
  sessionId: string | null;
  onSessionTainted: (tainted: boolean, reasons?: TaintReason[]) => void;
  busy: boolean;
  onBusy: (busy: boolean) => void;
  onAuditMutated: () => void;
}

type ActiveSource =
  | { kind: "preset"; presetId: string; label: string }
  | { kind: "file"; file: File }
  | null;

function formatBbox(box: number[]): string {
  return `[${box.map((n) => Number(n).toFixed(1)).join(", ")}]`;
}

function getSpanBboxes(span: PiiSpan): number[][] {
  if (Array.isArray(span.bboxes) && span.bboxes.length > 0) {
    return span.bboxes;
  }
  if (Array.isArray(span.bbox) && span.bbox.length === 4) {
    return [span.bbox];
  }
  return [];
}

export function PdfRedactor({
  packId, pack, sessionId, onSessionTainted, onAuditMutated, busy, onBusy,
}: PdfRedactorProps) {
  const [manualOverride, setManualOverride] = useState(false);
  const [spanFilterMode, setSpanFilterMode] = useState<"current_page" | "all_pages">("current_page");
  const [activeSource, setActiveSource] = useState<ActiveSource>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState<IngressResponse | null>(null);
  const [error, setError] = useState<AirlockApiError | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const preview = useRef<HTMLElement>(null);

  const presets = pack?.pdf_presets?.length ? pack.pdf_presets.map(preset =>
    DEFAULT_PDF_PRESETS.find(p => p.id === preset.id) ?? preset) : DEFAULT_PDF_PRESETS;
  const disabled = !sessionId || busy;
  const pageCount = result?.pdf?.page_count ?? 0;
  const page = result?.pdf?.rendered_page_index ?? 0;
  const all = result?.spans ?? [];
  const current = all.filter(span => span.page_index === page);
  const spans = spanFilterMode === "current_page" ? current : all;

  async function check(source: ActiveSource, nextPage = 0, turn = false) {
    if (!source || disabled) return;
    if (!turn) {
      setActiveSource(source);
      setResult(null);
      setSpanFilterMode("current_page");
    }
    onBusy(true);
    setIsLoading(true);
    setError(null);
    if (!turn && window.matchMedia("(max-width: 850px)").matches) preview.current?.focus();
    const cache = result?.pdf_cache_id ?? result?.pdf?.pdf_cache_id;
    try {
      if (turn && cache && result?.session_id === sessionId) {
        try {
          const res = await runIngressJson({
            pack_id: packId, pdf_cache_id: cache, page_index: nextPage, render_only: true,
          }, sessionId);
          setResult({...result, pdf: res.pdf, pdf_cache_id: res.pdf_cache_id ?? cache, taint: res.taint ?? result.taint});
          onSessionTainted(!!res.session_tainted, res.taint?.reasons);
          return;
        } catch (err) {
          if (toAirlockApiError(err).code !== "PDF_CACHE_MISS") throw err;
        }
      }
      const fields = {
        pack_id: packId,
        page_index: nextPage,
        tainted: turn ? Boolean(result?.taint?.manual_flag) : manualOverride,
      };
      const res = source.kind === "preset"
        ? await runIngressJson({...fields, pdf_preset: source.presetId}, sessionId)
        : await runIngressPdfUpload({...fields, file: source.file}, sessionId);
      setResult(res);
      onSessionTainted(!!res.session_tainted, res.taint?.reasons);
      onAuditMutated();
    } catch (err) {
      const failure = toAirlockApiError(err);
      if (failure.code.startsWith("PDF_")) {
        onSessionTainted(true, [{
          origin: "source_channel",
          code: "SOURCE_EXTERNAL_PDF",
          label: "External PDF",
          detail: "External PDF is treated as untrusted by policy.",
        }]);
      }
      setError(failure);
    } finally {
      setIsLoading(false);
      onBusy(false);
    }
  }

  function upload(file?: File) {
    if (!file || disabled) return;
    if (!/\.pdf$/i.test(file.name) && file.type !== "application/pdf") {
      setError(new AirlockApiError({status: 422, code: "EXPECTED_PDF", message: "Choose a PDF file."}));
      return;
    }
    void check({kind: "file", file});
  }

  return <div className="workbench pdf">
    <section className="panel">
      <div className="panel-head"><h2><FileText/>Choose a PDF</h2></div>
      <div className="pad stack">
        <Button className={"drop " + (isDragging ? "over" : "")} disabled={disabled}
          title="Choose a text PDF to upload to the AgentAirlock server and check it immediately"
          onClick={() => fileInputRef.current?.click()}
          onDragOver={e => {e.preventDefault(); setIsDragging(true);}}
          onDragLeave={() => setIsDragging(false)}
          onDrop={e => {e.preventDefault(); setIsDragging(false); upload(e.dataTransfer.files[0]);}}>
          <Upload/><strong>Upload a PDF</strong><span>or drop a file here</span>
          <small>Up to 10 MB and 25 pages</small>
        </Button>
        <input ref={fileInputRef} hidden type="file" accept="application/pdf,.pdf" aria-label="PDF file"
          onChange={e => {upload(e.target.files?.[0]); e.target.value = "";}}/>
        <p>Files go to the AgentAirlock server for checking. No AI provider or key is needed. Use sample data and check the preview for missed details.</p>
        <h3>Or try a sample</h3>
        <div className="samples">{presets.map(preset => <Button key={preset.id} title={preset.description}
          disabled={disabled} aria-pressed={activeSource?.kind === "preset" && activeSource.presetId === preset.id}
          onClick={() => check({kind: "preset", presetId: preset.id, label: preset.label})}>
          <span><strong>{preset.label}</strong><small>{preset.description}</small></span><ChevronRight/>
        </Button>)}</div>
        <label className="check"><input type="checkbox" checked={manualOverride} disabled={busy}
          onChange={e => setManualOverride(e.target.checked)}/>Force untrusted flag (manual override)</label>
        <small>PDFs are automatically treated as untrusted by policy and restrict risky actions for the rest of this session.</small>
      </div>
    </section>
    <section className="panel result" tabIndex={-1} ref={preview} aria-label="PDF preview">
      <div className="panel-head"><h2><ScanLine/>Page preview</h2></div>
      {isLoading ? <div className="empty" role="status"><ScanLine/><h3>Checking the PDF…</h3></div> :
        !error && !result ? <div className="empty"><ScanLine/><h3>See what gets hidden</h3>
          <p>Choose a file to preview a page with black boxes over detected private details.</p></div> :
        <div className="pad stack">
          <strong>{activeSource?.kind === "file" ? activeSource.file.name : activeSource?.label}</strong>
          <ErrorBanner error={error} context="pdf" onDismiss={() => setError(null)}/>
          {result?.taint && <TaintProvenance taint={result.taint}/>}
          {result?.pdf && <>
            <div className="between">
              <span>{result.pdf.redacted_bbox_count} boxes on this page</span>
              <div className="row pages">
                <Button className="secondary icon" title="View the previous page" aria-label="Previous page" disabled={disabled || page === 0}
                  onClick={() => check(activeSource, page-1, true)}><ChevronLeft/></Button>
                <select title="Jump to a page" aria-label="PDF page" value={page} disabled={disabled}
                  onChange={e => check(activeSource, Number(e.target.value), true)}>
                  {Array.from({length: pageCount}, (_, i) => <option key={i} value={i}>Page {i+1} of {pageCount}</option>)}
                </select>
                <Button className="secondary icon" title="View the next page" aria-label="Next page" disabled={disabled || page >= pageCount-1}
                  onClick={() => check(activeSource, page+1, true)}><ChevronRight/></Button>
              </div>
            </div>
            <div className="preview">
              <Image src={"data:image/png;base64," + result.pdf.redacted_png_base64} alt={"Page " + (page+1) + " with sensitive details hidden"}
                width={900} height={1165} unoptimized/>
            </div>
            <Disclosure label={"Detected details (" + all.length + ")"} title="Inspect detected values, replacement codes and box positions">
              <div className="segments">
                <Button title="Show details for the displayed page" aria-pressed={spanFilterMode === "current_page"} onClick={() => setSpanFilterMode("current_page")}>This page ({current.length})</Button>
                <Button title="Show details for the entire PDF" aria-pressed={spanFilterMode === "all_pages"} onClick={() => setSpanFilterMode("all_pages")}>All pages ({all.length})</Button>
              </div>
              <div className="scroll"><table>
                <thead><tr><th>Page</th><th>Type</th><th>Check</th><th>Replacement</th><th>Box coordinates</th></tr></thead>
                <tbody>{spans.map((span, i) => <tr key={i}>
                  <td>{(span.page_index ?? 0)+1}</td><td title={span.entity_type}>{privateFieldName(span.entity_type)}</td>
                  <td><DetectorBadge detector={span.detector}/></td><td>{span.token}</td>
                  <td>{getSpanBboxes(span).map((box, j) => <div key={j}>{formatBbox(box)}</div>)}</td>
                </tr>)}</tbody>
              </table></div>
              {!spans.length && <p>No private details detected in this selection.</p>}
            </Disclosure>
            <Disclosure label="Extracted text" title="Show text from the document with private details replaced">
              <pre>{result.masked_text || "No text found."}</pre>
              <small>Checks used: {result.detectors_active.join(", ")}. Ignored placeholders: {result.escaped_literal_tokens}.</small>
            </Disclosure>
          </>}
        </div>}
    </section>
  </div>;
}
