"use client";

import type { AuditDecision, ExecutionMode, WriteStatus } from "@/lib/types";

interface StatusPillProps {
  value: AuditDecision | WriteStatus | string;
  size?: "xs" | "sm";
  className?: string;
}

export function StatusPill({ value, size = "sm", className = "" }: StatusPillProps) {
  const upper = String(value || "UNKNOWN").toUpperCase();

  let styles = "bg-slate-50 text-slate-700 border-slate-200";
  let dotColor = "bg-slate-400";

  if (upper === "ALLOW" || upper === "APPROVED" || upper === "EXECUTED") {
    styles = "bg-emerald-50 text-emerald-700 border-emerald-200";
    dotColor = "bg-emerald-500";
  } else if (upper === "BLOCK" || upper === "REJECTED") {
    styles = "bg-rose-50 text-rose-700 border-rose-200";
    dotColor = "bg-rose-500";
  } else if (upper === "STAGED" || upper === "PENDING") {
    styles = "bg-amber-50 text-amber-800 border-amber-200";
    dotColor = "bg-amber-500";
  } else if (upper === "TAINTED_SOURCE" || upper === "TAINTED") {
    styles = "bg-purple-50 text-purple-800 border-purple-200";
    dotColor = "bg-rose-600";
  } else if (upper === "VAULT_EXPIRED") {
    styles = "bg-slate-100 text-red-800 border-red-300";
    dotColor = "bg-red-600";
  }

  const sizeClass =
    size === "xs"
      ? "px-1.5 py-0.5 text-[11px] gap-1"
      : "px-2 py-0.5 text-xs gap-1.5";

  return (
    <span
      className={`inline-flex items-center rounded border font-mono font-medium tracking-tight leading-none ${styles} ${sizeClass} ${className}`}
    >
      <span className={`h-1.5 w-1.5 rounded-full shrink-0 ${dotColor}`} />
      {upper}
    </span>
  );
}

interface ExecutionModeBadgeProps {
  mode: ExecutionMode | null | undefined;
  provider?: string | null;
}

export function ExecutionModeBadge({ mode, provider }: ExecutionModeBadgeProps) {
  const normalized = String(mode || "deterministic_simulation").toLowerCase();

  if (normalized === "live_llm") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded border border-blue-200 bg-blue-50 px-2 py-0.5 text-xs font-medium text-blue-800">
        <span className="h-1.5 w-1.5 rounded-full bg-blue-600" />
        Live LLM{provider ? ` (${provider})` : ""}
      </span>
    );
  }

  if (normalized === "tier0_fallback_429") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded border border-amber-200 bg-amber-50 px-2 py-0.5 text-xs font-medium text-amber-800">
        <span className="h-1.5 w-1.5 rounded-full bg-amber-600" />
        429 Tier-0 Fallback
      </span>
    );
  }

  return (
    <span className="inline-flex items-center gap-1.5 rounded border border-slate-200 bg-slate-50 px-2 py-0.5 text-xs font-medium text-slate-700">
      <span className="h-1.5 w-1.5 rounded-full bg-slate-500" />
      Deterministic Simulation
    </span>
  );
}

interface DetectorBadgeProps {
  detector: string;
}

export function DetectorBadge({ detector }: DetectorBadgeProps) {
  const norm = detector.toLowerCase();
  const isNer = norm.includes("onnx") || norm.includes("ner");
  const isEscaped = norm.includes("escape");

  if (isEscaped) {
    return (
      <span className="inline-flex shrink-0 whitespace-nowrap items-center rounded border border-orange-200 bg-orange-50 px-1.5 py-0.5 font-mono text-[10px] font-medium text-orange-800">
        Escaped Token
      </span>
    );
  }

  if (isNer) {
    return (
      <span className="inline-flex shrink-0 whitespace-nowrap items-center rounded border border-indigo-200 bg-indigo-50 px-1.5 py-0.5 font-mono text-[10px] font-medium text-indigo-800">
        ONNX NER
      </span>
    );
  }

  return (
    <span className="inline-flex shrink-0 whitespace-nowrap items-center rounded border border-sky-200 bg-sky-50 px-1.5 py-0.5 font-mono text-[10px] font-medium text-sky-800">
      Regex/Checksum
    </span>
  );
}
