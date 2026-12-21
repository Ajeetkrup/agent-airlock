"use client";

import { AlertTriangle, Lock, ShieldAlert, X } from "lucide-react";
import type { AirlockApiError } from "@/lib/api-client";

interface ErrorBannerProps {
  error: AirlockApiError | null;
  onDismiss?: () => void;
  titleOverride?: string;
  context?: "approval" | "session";
}

function getBannerMeta(
  error: AirlockApiError,
  context: "approval" | "session" = "session",
) {
  switch (error.status) {
    case 401:
      return {
        title: "401 Unminted Session — Ephemeral vault session required",
        hint: "Click Rotate Session in the top bar to mint a fresh in-memory X-Airlock-Session.",
        containerClass: "border-amber-300 bg-amber-50 text-amber-950",
        badgeClass: "border-amber-300 bg-white text-amber-900",
        icon: Lock,
      };
    case 403:
      return {
        title: "403 Forbidden — Reviewer authentication required",
        hint: "Provide a valid X-Reviewer-Token in memory (local dev default: dev-reviewer-token).",
        containerClass: "border-rose-300 bg-rose-50 text-rose-900",
        badgeClass: "border-rose-300 bg-white text-rose-800",
        icon: Lock,
      };
    case 409:
      return {
        title: "409 Conflict — Idempotency / State guard triggered",
        hint: "Airlock blocked a duplicate idempotency key or concurrent state transition atomically.",
        containerClass: "border-amber-300 bg-amber-50 text-amber-950",
        badgeClass: "border-amber-300 bg-white text-amber-900",
        icon: ShieldAlert,
      };
    case 410:
      return {
        title:
          context === "approval"
            ? "410 VAULT_EXPIRED — Ephemeral PII session expired before approval"
            : "410 VAULT_EXPIRED — Active vault session expired",
        hint:
          context === "approval"
            ? "Live detokenization tokens are no longer in RAM. The 2PC approval was fail-closed and logged to the Audit Ledger."
            : "Your ephemeral X-Airlock-Session expired or was evicted from RAM. Click Rotate Session in the top bar to mint a fresh session and retry.",
        containerClass: "border-red-300 bg-slate-100 text-red-900",
        badgeClass: "border-red-300 bg-white text-red-800",
        icon: AlertTriangle,
      };
    case 413:
      return {
        title: "413 Payload Too Large — PDF or body bulkhead limit exceeded",
        hint: "Airlock enforces strict 10 MB upload, 25-page, and 2400 pt MediaBox caps before rendering.",
        containerClass: "border-rose-300 bg-rose-50 text-rose-900",
        badgeClass: "border-rose-300 bg-white text-rose-800",
        icon: ShieldAlert,
      };
    case 422:
      return {
        title: "422 Fail-Closed Rejection — Unsafe document or invalid policy",
        hint: "Hybrid raster scans, encrypted PDFs, embedded JavaScript, or malformed YAML policies are rejected fail-closed.",
        containerClass: "border-rose-300 bg-rose-50 text-rose-900",
        badgeClass: "border-rose-300 bg-white text-rose-800",
        icon: ShieldAlert,
      };
    case 429:
      return {
        title: "429 Rate Limit / Bulkhead Saturated",
        hint: "Per-IP rate limiter or pool admission semaphore rejected the burst cleanly.",
        containerClass: "border-amber-300 bg-amber-50 text-amber-950",
        badgeClass: "border-amber-300 bg-white text-amber-900",
        icon: AlertTriangle,
      };
    default:
      return {
        title:
          error.status === 0
            ? "Backend Connection Error"
            : `HTTP ${error.status} — Request Failed`,
        hint:
          error.code === "BACKEND_UNREACHABLE"
            ? "Start the FastAPI backend (uvicorn main:app --port 8000) or update NEXT_PUBLIC_BACKEND_URL."
            : "Inspect the diagnostic code and traceparent below.",
        containerClass: "border-rose-300 bg-rose-50 text-rose-900",
        badgeClass: "border-rose-300 bg-white text-rose-800",
        icon: AlertTriangle,
      };
  }
}

export function ErrorBanner({
  error,
  onDismiss,
  titleOverride,
  context = "session",
}: ErrorBannerProps) {
  if (!error) return null;

  const meta = getBannerMeta(error, context);
  const Icon = meta.icon;

  return (
    <div
      role="alert"
      className={`rounded-md border px-3.5 py-3 text-sm ${meta.containerClass}`}
    >
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-start gap-2.5 min-w-0">
          <Icon className="mt-0.5 h-4 w-4 shrink-0" strokeWidth={1.75} />
          <div className="min-w-0 space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-semibold">
                {titleOverride || meta.title}
              </span>
              <span
                className={`rounded border px-1.5 py-0.5 font-mono text-[11px] font-medium ${meta.badgeClass}`}
              >
                {error.code}
              </span>
              {error.traceparent && (
                <span className="font-mono text-[11px] opacity-80 truncate">
                  trace: {error.traceparent}
                </span>
              )}
            </div>
            <p className="font-mono text-xs leading-relaxed break-words">
              {error.message}
            </p>
            <p className="text-xs opacity-85">{meta.hint}</p>
          </div>
        </div>
        {onDismiss && (
          <button
            type="button"
            onClick={onDismiss}
            aria-label="Dismiss alert"
            className="rounded p-1 hover:bg-black/5 transition-colors shrink-0"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        )}
      </div>
    </div>
  );
}
