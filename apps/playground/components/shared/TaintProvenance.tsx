import { Flag, History, Inbox, ScanSearch, ShieldAlert, ShieldCheck } from "lucide-react";
import { sourceChannelName, taintOriginLabel } from "@/lib/pack-meta";
import type { TaintAssessment, TaintOrigin, TaintReason } from "@/lib/types";

function OriginIcon({ origin }: { origin: TaintOrigin }) {
  switch (origin) {
    case "source_channel":
      return <Inbox size={13} />;
    case "content_detected":
      return <ScanSearch size={13} />;
    case "session_inherited":
      return <History size={13} />;
    case "manual_flag":
    default:
      return <Flag size={13} />;
  }
}

function formatReasonLine(reason: TaintReason): string {
  if (reason.origin === "source_channel") {
    return `${reason.label} — automatically treated as untrusted by policy`;
  }
  if (reason.origin === "content_detected") {
    if (reason.code === "ONNX_PROMPT_INJECTION" && typeof reason.score === "number") {
      return `Prompt Injection Guard flagged embedded instructions (${Math.round(reason.score * 100)}% confidence)`;
    }
    return reason.detail || reason.label;
  }
  if (reason.origin === "session_inherited") {
    return reason.detail || "Inherited from an earlier untrusted request in this session.";
  }
  return reason.detail || "Marked untrusted manually via request flag.";
}

export function OriginChip({ origin }: { origin: TaintOrigin | string }) {
  const normalized = (origin || "manual_flag") as TaintOrigin;
  return (
    <span className={`origin-chip origin-${normalized}`} title={normalized}>
      <OriginIcon origin={normalized} />
      {taintOriginLabel(normalized)}
    </span>
  );
}

export function TaintProvenance({ taint }: { taint?: TaintAssessment | null }) {
  if (!taint) return null;

  const sourceLabel = sourceChannelName(taint.input_source);
  const riskPct =
    typeof taint.content_score === "number" ? Math.round(taint.content_score * 100) : null;

  if (!taint.effective_tainted) {
    return (
      <div className="provenance trusted" aria-label="Trust and taint assessment">
        <div className="provenance-head">
          <span className="provenance-title">
            <ShieldCheck size={16} />
            Trusted input
          </span>
          {riskPct !== null && (
            <span className="provenance-score" title="Local ONNX prompt-injection risk score">
              {riskPct}% injection risk
            </span>
          )}
        </div>
        <small>{sourceLabel} · No embedded instructions detected</small>
      </div>
    );
  }

  const reasons = taint.reasons ?? [];

  return (
    <div className="provenance untrusted" aria-label="Trust and taint assessment">
      <div className="provenance-head">
        <span className="provenance-title">
          <ShieldAlert size={16} />
          Trust &amp; taint assessment
        </span>
        <div className="provenance-meta">
          <span className="provenance-source">{sourceLabel}</span>
          {riskPct !== null && (
            <span className="provenance-score" title="Local ONNX prompt-injection risk score">
              {riskPct}% injection risk
            </span>
          )}
        </div>
      </div>
      {reasons.length > 0 ? (
        <ul className="provenance-list">
          {reasons.map((reason, idx) => (
            <li key={`${reason.origin}-${reason.code}-${idx}`}>
              <OriginChip origin={reason.origin} />
              <span className="provenance-detail">{formatReasonLine(reason)}</span>
            </li>
          ))}
        </ul>
      ) : (
        <small>Treated as untrusted under active session rules.</small>
      )}
    </div>
  );
}
