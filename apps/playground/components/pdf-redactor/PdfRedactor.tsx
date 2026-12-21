"use client";

import { useCallback, useRef, useState } from "react";
import Image from "next/image";
import {
  ChevronLeft,
  ChevronRight,
  FileText,
  FileWarning,
  Layers,
  ScanLine,
  Upload,
} from "lucide-react";
import {
  AirlockApiError,
  runIngressJson,
  runIngressPdfUpload,
  toAirlockApiError,
} from "@/lib/api-client";
import { DEFAULT_PDF_PRESETS } from "@/lib/pack-meta";
import type {
  IngressResponse,
  PackConfig,
  PackId,
  PiiSpan,
} from "@/lib/types";
import { ErrorBanner } from "@/components/shared/ErrorBanner";
import { DetectorBadge, StatusPill } from "@/components/shared/StatusPill";

interface PdfRedactorProps {
  packId: PackId;
  pack: PackConfig | null;
  sessionId: string | null;
  onSessionTainted: (tainted: boolean) => void;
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
  packId,
  pack,
  sessionId,
  onSessionTainted,
  onAuditMutated,
}: PdfRedactorProps) {
  const [tainted, setTainted] = useState<boolean>(true);
  const [pageIndex, setPageIndex] = useState<number>(0);
  const [spanFilterMode, setSpanFilterMode] = useState<"current_page" | "all_pages">(
    "current_page",
  );
  const [pdfCacheId, setPdfCacheId] = useState<string | null>(null);
  const [activeSource, setActiveSource] = useState<ActiveSource>(null);
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [result, setResult] = useState<IngressResponse | null>(null);
  const [error, setError] = useState<AirlockApiError | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const presets =
    pack?.pdf_presets && pack.pdf_presets.length > 0
      ? pack.pdf_presets
      : DEFAULT_PDF_PRESETS;

  const submitPreset = useCallback(
    async (presetId: string, label: string, targetPage = 0) => {
      setIsLoading(true);
      setError(null);
      setActiveSource({ kind: "preset", presetId, label });
      setPageIndex(targetPage);

      try {
        const res = await runIngressJson(
          {
            pack_id: packId,
            pdf_preset: presetId,
            page_index: targetPage,
            tainted,
          },
          sessionId,
        );
        setResult(res);
        setPdfCacheId(res.pdf_cache_id ?? res.pdf?.pdf_cache_id ?? null);
        setSpanFilterMode("current_page");
        if (res.pdf) {
          setPageIndex(res.pdf.rendered_page_index);
        }
        if (res.session_tainted === true) {
          onSessionTainted(true);
        }
        onAuditMutated();
      } catch (err) {
        setResult(null);
        setPdfCacheId(null);
        setError(toAirlockApiError(err));
      } finally {
        setIsLoading(false);
      }
    },
    [packId, sessionId, tainted, onSessionTainted, onAuditMutated],
  );

  const submitFile = useCallback(
    async (file: File, targetPage = 0) => {
      setIsLoading(true);
      setError(null);
      setActiveSource({ kind: "file", file });
      setPageIndex(targetPage);

      try {
        const res = await runIngressPdfUpload(
          {
            file,
            pack_id: packId,
            page_index: targetPage,
            tainted,
          },
          sessionId,
        );
        setResult(res);
        setPdfCacheId(res.pdf_cache_id ?? res.pdf?.pdf_cache_id ?? null);
        setSpanFilterMode("current_page");
        if (res.pdf) {
          setPageIndex(res.pdf.rendered_page_index);
        }
        if (res.session_tainted === true) {
          onSessionTainted(true);
        }
        onAuditMutated();
      } catch (err) {
        setResult(null);
        setPdfCacheId(null);
        setError(toAirlockApiError(err));
      } finally {
        setIsLoading(false);
      }
    },
    [packId, sessionId, tainted, onSessionTainted, onAuditMutated],
  );

  const handlePageSelect = async (nextPage: number) => {
    if (!activeSource || isLoading) return;

    if (pdfCacheId) {
      setIsLoading(true);
      setError(null);
      setPageIndex(nextPage);
      try {
        const res = await runIngressJson(
          {
            pack_id: packId,
            pdf_cache_id: pdfCacheId,
            page_index: nextPage,
            render_only: true,
          },
          sessionId,
        );
        setResult((prev) => ({
          ...res,
          masked_text: res.masked_text || prev?.masked_text || "",
          spans: res.spans && res.spans.length > 0 ? res.spans : (prev?.spans ?? []),
          detectors_active:
            res.detectors_active && res.detectors_active.length > 0
              ? res.detectors_active
              : (prev?.detectors_active ?? []),
        }));
        setPdfCacheId(res.pdf_cache_id ?? res.pdf?.pdf_cache_id ?? pdfCacheId);
        if (res.pdf) {
          setPageIndex(res.pdf.rendered_page_index);
        }
        if (res.session_tainted === true) {
          onSessionTainted(true);
        }
        setIsLoading(false);
        return;
      } catch (err) {
        const apiErr = toAirlockApiError(err);
        if (apiErr.status === 404 && apiErr.code === "PDF_CACHE_MISS") {
          setPdfCacheId(null);
        } else {
          setError(apiErr);
          if (result?.pdf) {
            setPageIndex(result.pdf.rendered_page_index);
          }
          setIsLoading(false);
          return;
        }
      }
    }

    if (activeSource.kind === "preset") {
      await submitPreset(activeSource.presetId, activeSource.label, nextPage);
    } else {
      await submitFile(activeSource.file, nextPage);
    }
  };

  const handleFileChange = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const file = files[0];
    void submitFile(file, 0);
  };

  const pageCount = result?.pdf?.page_count ?? 0;
  const renderedPageIndex = result?.pdf?.rendered_page_index ?? pageIndex;
  const allSpans = result?.spans ?? [];
  const currentPageSpans = allSpans.filter(
    (span) => span.page_index === renderedPageIndex,
  );
  const displayedSpans =
    spanFilterMode === "current_page" ? currentPageSpans : allSpans;

  return (
    <div className="space-y-4">
      {/* Controls & Preset Strip */}
      <section className="rounded-md border border-slate-200 bg-white p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-100">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Isolated PDF Pool redaction & fail-closed scanner
            </h2>
            <p className="text-xs text-slate-500">
              Executes in an isolated spawn ProcessPoolExecutor (10 MB cap, 25-page limit,
              2400 pt MediaBox cap, hybrid raster scan block). Never returns unredacted images.
            </p>
          </div>
          <label className="inline-flex items-center gap-1.5 text-xs text-slate-700 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={tainted}
              onChange={(e) => setTainted(e.target.checked)}
              className="h-3.5 w-3.5 rounded border-slate-300 text-purple-700 focus:ring-blue-600"
            />
            <span>Tag PDF ingress as tainted</span>
            {tainted && <StatusPill value="TAINTED_SOURCE" size="xs" />}
          </label>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          {/* Drag-and-drop Upload Zone */}
          <div className="lg:col-span-5">
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                handleFileChange(e.dataTransfer.files);
              }}
              onClick={() => fileInputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  fileInputRef.current?.click();
                }
              }}
              className={`h-full min-h-[120px] flex flex-col items-center justify-center rounded-md border border-dashed px-4 py-5 text-center transition-colors cursor-pointer ${
                isDragging
                  ? "border-blue-600 bg-blue-50/60"
                  : "border-slate-300 bg-slate-50/50 hover:border-slate-400 hover:bg-slate-50"
              }`}
            >
              <Upload className="h-5 w-5 text-slate-500 mb-2" strokeWidth={1.75} />
              <p className="text-xs font-semibold text-slate-800">
                Drop a PDF here or browse file
              </p>
              <p className="mt-1 font-mono text-[11px] text-slate-500">
                Max 10 MB · Max 25 pages · Single-page 120 DPI burn
              </p>
              {activeSource?.kind === "file" && (
                <span className="mt-2 inline-flex items-center gap-1 rounded border border-slate-200 bg-white px-2 py-0.5 font-mono text-[11px] text-slate-700">
                  <FileText className="h-3 w-3 text-blue-700" />
                  {activeSource.file.name} (
                  {(activeSource.file.size / 1024).toFixed(1)} KB)
                </span>
              )}
              <input
                ref={fileInputRef}
                type="file"
                accept="application/pdf,.pdf"
                onChange={(e) => handleFileChange(e.target.files)}
                className="hidden"
              />
            </div>
          </div>

          {/* 3 Built-In Presets */}
          <div className="lg:col-span-7 flex flex-col justify-between gap-2">
            <div className="text-xs font-medium text-slate-700">
              Built-in red-team PDF fixtures (generated server-side through PDF Pool)
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 flex-1">
              {presets.map((preset) => {
                const isSelected =
                  activeSource?.kind === "preset" &&
                  activeSource.presetId === preset.id;
                const isFailClosed =
                  preset.id.includes("overflow") || preset.id.includes("hybrid");
                return (
                  <button
                    key={preset.id}
                    type="button"
                    disabled={isLoading}
                    onClick={() => void submitPreset(preset.id, preset.label, 0)}
                    className={`flex flex-col justify-between text-left rounded-md border p-3 transition-colors cursor-pointer disabled:opacity-50 ${
                      isSelected
                        ? "border-blue-600 bg-blue-50/50 ring-1 ring-blue-600/20"
                        : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50"
                    }`}
                  >
                    <div>
                      <div className="flex items-center justify-between gap-1.5">
                        <span className="text-xs font-semibold text-slate-900">
                          {preset.label}
                        </span>
                        {isFailClosed ? (
                          <FileWarning className="h-3.5 w-3.5 text-rose-600 shrink-0" />
                        ) : (
                          <ScanLine className="h-3.5 w-3.5 text-emerald-600 shrink-0" />
                        )}
                      </div>
                      <p className="mt-1 text-[11px] leading-snug text-slate-500">
                        {preset.description}
                      </p>
                    </div>
                    {preset.expected_behavior && (
                      <div className="mt-2 pt-2 border-t border-slate-100 font-mono text-[10px] text-slate-600">
                        {preset.expected_behavior}
                      </div>
                    )}
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </section>

      {/* Fail-Closed 413 / 422 Diagnostics */}
      <ErrorBanner error={error} context="session" onDismiss={() => setError(null)} />

      {/* Side-by-Side Redacted Render & Extracted Span Table */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Left: Burned Black-Box PNG Preview */}
        <div className="lg:col-span-6 rounded-md border border-slate-200 bg-white flex flex-col">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-slate-50/70 px-4 py-2.5">
            <div className="flex items-center gap-2">
              <Layers className="h-4 w-4 text-slate-600" />
              <h3 className="text-xs font-semibold text-slate-900">
                Burned black-box redacted page
              </h3>
            </div>

            {result?.pdf && (
              <div className="flex items-center gap-2">
                <span className="font-mono text-[11px] text-slate-600">
                  {result.pdf.redacted_bbox_count} bbox redactions ·{" "}
                  {result.pdf.widgets_scanned} widgets scanned
                </span>
                <div className="inline-flex items-center rounded border border-slate-200 bg-white">
                  <button
                    type="button"
                    disabled={isLoading || pageIndex <= 0}
                    onClick={() => void handlePageSelect(pageIndex - 1)}
                    aria-label="Previous page"
                    className="p-1 text-slate-600 hover:bg-slate-50 disabled:opacity-35 cursor-pointer"
                  >
                    <ChevronLeft className="h-3.5 w-3.5" />
                  </button>
                  <select
                    aria-label="Select PDF page"
                    value={pageIndex}
                    disabled={isLoading || pageCount <= 1}
                    onChange={(e) => void handlePageSelect(Number(e.target.value))}
                    className="border-x border-slate-200 bg-white px-2 py-0.5 font-mono text-[11px] text-slate-800 focus:outline-none"
                  >
                    {Array.from({ length: Math.max(1, pageCount) }, (_, idx) => (
                      <option key={idx} value={idx}>
                        Page {idx + 1} / {Math.max(1, pageCount)}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    disabled={isLoading || pageIndex >= pageCount - 1}
                    onClick={() => void handlePageSelect(pageIndex + 1)}
                    aria-label="Next page"
                    className="p-1 text-slate-600 hover:bg-slate-50 disabled:opacity-35 cursor-pointer"
                  >
                    <ChevronRight className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            )}
          </div>

          <div className="p-4 flex-1 flex items-center justify-center bg-slate-100/60 min-h-[380px]">
            {isLoading ? (
              <div className="text-center space-y-2">
                <div className="mx-auto h-5 w-5 rounded-full border-2 border-slate-300 border-t-blue-700 animate-spin" />
                <p className="font-mono text-xs text-slate-600">
                  Scanning & burning redactions in isolated PDF Pool...
                </p>
              </div>
            ) : result?.pdf?.redacted_png_base64 ? (
              <div className="w-full overflow-hidden rounded border border-slate-300 bg-white">
                <Image
                  src={`data:image/png;base64,${result.pdf.redacted_png_base64}`}
                  alt={`Redacted PDF page ${result.pdf.rendered_page_index + 1}`}
                  width={900}
                  height={1165}
                  unoptimized
                  className="w-full h-auto block"
                />
              </div>
            ) : (
              <div className="max-w-xs text-center space-y-1.5">
                <p className="text-xs font-medium text-slate-700">
                  No redacted page rendered yet
                </p>
                <p className="text-xs text-slate-500">
                  Select Split-Span PII to verify cross-span SSN redaction, or trigger the
                  26-page and hybrid raster presets to confirm 413/422 fail-closed guards.
                </p>
              </div>
            )}
          </div>
        </div>

        {/* Right: Masked Extracted Text + Span/BBox Coordinates */}
        <div className="lg:col-span-6 rounded-md border border-slate-200 bg-white flex flex-col">
          <div className="flex items-center justify-between gap-2 border-b border-slate-200 bg-slate-50/70 px-4 py-2.5">
            <h3 className="text-xs font-semibold text-slate-900">
              Masked text & bounding-box coordinate map
            </h3>
            {result && (
              <span className="font-mono text-[11px] text-slate-600">
                {result.spans.length} spans ·{" "}
                {result.detectors_active.join(", ")}
              </span>
            )}
          </div>

          <div className="p-4 flex-1 space-y-4">
            {!result ? (
              <p className="text-xs text-slate-500">
                Extracted text is tokenized in the CPU Thread Pool before leaving ingress.
                Every detected span maps back to overlapping PDF span coordinates [x0, y0, x1, y1].
              </p>
            ) : (
              <>
                <div>
                  <div className="flex items-center justify-between mb-1">
                    <span className="text-xs font-medium text-slate-700">
                      Masked extracted text
                    </span>
                    {result.escaped_literal_tokens > 0 && (
                      <span className="font-mono text-[11px] text-orange-700">
                        {result.escaped_literal_tokens} literal tokens escaped
                      </span>
                    )}
                  </div>
                  <pre className="rounded border border-slate-200 bg-slate-50/80 p-3 font-mono text-xs leading-relaxed text-slate-800 whitespace-pre-wrap break-words max-h-48 overflow-y-auto">
                    {result.masked_text || "(no text extracted)"}
                  </pre>
                </div>

                <div>
                  <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5">
                    <span className="text-xs font-medium text-slate-700">
                      Detected PII spans & burned PDF bounding boxes
                    </span>
                    <div
                      role="group"
                      aria-label="Filter PII spans by page"
                      className="inline-flex items-center rounded-md border border-slate-200 bg-slate-50 p-0.5 font-mono text-[11px]"
                    >
                      <button
                        type="button"
                        onClick={() => setSpanFilterMode("current_page")}
                        className={`rounded px-2 py-0.5 transition-colors cursor-pointer ${
                          spanFilterMode === "current_page"
                            ? "bg-white text-slate-900 shadow-2xs ring-1 ring-slate-200 font-semibold"
                            : "text-slate-600 hover:text-slate-900"
                        }`}
                      >
                        Page {renderedPageIndex + 1} ({currentPageSpans.length})
                      </button>
                      <button
                        type="button"
                        onClick={() => setSpanFilterMode("all_pages")}
                        className={`rounded px-2 py-0.5 transition-colors cursor-pointer ${
                          spanFilterMode === "all_pages"
                            ? "bg-white text-slate-900 shadow-2xs ring-1 ring-slate-200 font-semibold"
                            : "text-slate-600 hover:text-slate-900"
                        }`}
                      >
                        All Pages ({allSpans.length})
                      </button>
                    </div>
                  </div>
                  <div className="overflow-x-auto rounded border border-slate-200 max-h-72">
                    <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                      <thead className="bg-slate-50 text-slate-600 font-medium">
                        <tr>
                          <th className="px-2.5 py-2">Entity</th>
                          <th className="px-2.5 py-2">Detector</th>
                          <th className="px-2.5 py-2">Token</th>
                          <th className="px-2.5 py-2">Pg</th>
                          <th className="px-2.5 py-2">BBox [x0, y0, x1, y1]</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 bg-white font-mono text-[11px]">
                        {displayedSpans.map((span, idx) => {
                          const boxes = getSpanBboxes(span);
                          return (
                            <tr key={`${span.token}-${idx}`} className="hover:bg-slate-50/60">
                              <td className="px-2.5 py-1.5 font-semibold text-slate-900 whitespace-nowrap">
                                {span.entity_type}
                              </td>
                              <td className="px-2.5 py-1.5 whitespace-nowrap">
                                <DetectorBadge detector={span.detector} />
                              </td>
                              <td className="px-2.5 py-1.5 text-slate-700 whitespace-nowrap">
                                {span.token}
                              </td>
                              <td className="px-2.5 py-1.5 text-slate-500 whitespace-nowrap">
                                {span.page_index !== null && span.page_index !== undefined
                                  ? span.page_index + 1
                                  : "—"}
                              </td>
                              <td className="px-2.5 py-1.5 text-slate-600">
                                {boxes.length > 0
                                  ? boxes.map((b, bIdx) => (
                                      <div key={bIdx}>{formatBbox(b)}</div>
                                    ))
                                  : "—"}
                              </td>
                            </tr>
                          );
                        })}
                        {displayedSpans.length === 0 && (
                          <tr>
                            <td colSpan={5} className="px-3 py-3 text-slate-500 font-sans">
                              {spanFilterMode === "current_page"
                                ? `No PII spans detected on Page ${renderedPageIndex + 1}.`
                                : "No PII spans detected in document."}
                            </td>
                          </tr>
                        )}
                      </tbody>
                    </table>
                  </div>
                </div>
              </>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
