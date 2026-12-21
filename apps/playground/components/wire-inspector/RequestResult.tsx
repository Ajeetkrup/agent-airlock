import { Ban, CheckCircle2, Clock3, Repeat2 } from "lucide-react";
import type { PiiSpan, SimulateRequest, SimulateResponse, SimulateStageEvent } from "@/lib/types";
import { MODELS } from "@/lib/local-models";
import { actionName, privateFieldName, taintOriginLabel } from "@/lib/pack-meta";
import { Button, CopyButton, Disclosure, JsonView } from "../shared/Controls";
import { DetectorBadge } from "../shared/StatusPill";
import { TaintProvenance } from "../shared/TaintProvenance";

interface TextSegment {
  text: string;
  span?: PiiSpan;
}

function segmentRawInput(rawText: string, spans: PiiSpan[]): TextSegment[] {
  if (!rawText) return [];
  // The server counts Unicode code points rather than UTF-16 code units.
  const chars = Array.from(rawText);
  const valid = [...spans]
    .filter(
      (s) =>
        typeof s.start === "number" &&
        typeof s.end === "number" &&
        s.start >= 0 &&
        s.end > s.start &&
        s.end <= chars.length,
    )
    .sort((a, b) => a.start - b.start || b.end - a.end);

  const segments: TextSegment[] = [];
  let cursor = 0;
  for (const span of valid) {
    if (span.start < cursor) continue;
    if (span.start > cursor) {
      segments.push({ text: chars.slice(cursor, span.start).join("") });
    }
    segments.push({ text: chars.slice(span.start, span.end).join(""), span });
    cursor = span.end;
  }
  if (cursor < chars.length) {
    segments.push({ text: chars.slice(cursor).join("") });
  }
  return segments;
}

interface MaskedPart {
  kind: "plain" | "token" | "escaped";
  text: string;
  detector?: string;
  entityType?: string;
}

function parseMaskedTokens(maskedText: string, spans: PiiSpan[]): MaskedPart[] {
  if (!maskedText) return [];
  const tokenMap = new Map<string, PiiSpan>();
  for (const span of spans) {
    if (span.token) {
      tokenMap.set(span.token, span);
    }
  }

  const regex = /(\[ESCAPED_TOKEN:[^\]]+\]|<[A-Z0-9_]+_[0-9a-f]{4,32}>)/g;
  const parts: MaskedPart[] = [];
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = regex.exec(maskedText)) !== null) {
    if (match.index > lastIndex) {
      parts.push({ kind: "plain", text: maskedText.slice(lastIndex, match.index) });
    }
    const matched = match[0];
    if (matched.startsWith("[ESCAPED_TOKEN:")) {
      parts.push({ kind: "escaped", text: matched, detector: "escaped_literal" });
    } else {
      const span = tokenMap.get(matched);
      parts.push({
        kind: "token",
        text: matched,
        detector: span?.detector || "regex_checksum",
        entityType: span?.entity_type,
      });
    }
    lastIndex = match.index + matched.length;
  }
  if (lastIndex < maskedText.length) {
    parts.push({ kind: "plain", text: maskedText.slice(lastIndex) });
  }
  return parts;
}

function normalizeSqlTable(
  sqlResult: SimulateResponse["egress"]["sql_result"],
): { columns: string[]; rows: unknown[][] } | null {
  if (!sqlResult) return null;
  if (Array.isArray(sqlResult)) {
    if (sqlResult.length === 0) return { columns: [], rows: [] };
    const cols = Object.keys(sqlResult[0] ?? {});
    const rows = sqlResult.map((r) => cols.map((c) => r[c]));
    return { columns: cols, rows };
  }
  if (Array.isArray(sqlResult.columns) && Array.isArray(sqlResult.rows)) {
    return { columns: sqlResult.columns, rows: sqlResult.rows };
  }
  return null;
}


const ruleReasons: Record<string, string> = {
  TAINT_DESTRUCTIVE_BLOCK: "This action is too risky when the session includes untrusted content.",
  TAINT_BOUNDED_STAGE: "A person must review this change because the session includes untrusted content.",
  TIER0_UNEXPECTED_SQL_BLOCK: "Only a database search can include a SQL query.",
  TIER0_SQL_AST_BLOCK: "This query failed the safety check. Only a single read from approved tables is allowed.",
  TIER0_SQL_ALLOW: "The query only reads approved data. See the returned rows below.",
  TIER0_INVALID_AMOUNT_BLOCK: "The amount must be a valid number greater than or equal to zero.",
  TIER0_ALLOW: "The proposed action passed the safety rules for this scenario.",
  WRITE_2PC_STAGE: "This change needs a person’s approval before it can proceed.",
};

function summarizeTriggers(result: SimulateResponse): string {
  const taint = result.taint ?? result.egress.taint ?? result.ingress.taint;
  if (!taint || !taint.reasons?.length) return "";
  const parts: string[] = [];
  for (const r of taint.reasons) {
    const label = r.origin === "source_channel" ? r.label : taintOriginLabel(r.origin);
    if (label && !parts.includes(label)) parts.push(label);
  }
  return parts.join(" + ");
}

function explain(result: SimulateResponse) {
  const { rule_id, reason } = result.egress;
  const triggers = summarizeTriggers(result);
  if (rule_id === "TAINT_DESTRUCTIVE_BLOCK" && triggers) {
    return `This action was blocked because the input was flagged as untrusted (${triggers}).`;
  }
  if (rule_id === "TAINT_BOUNDED_STAGE" && triggers) {
    return `A person must review this change because the input was flagged as untrusted (${triggers}).`;
  }
  if (rule_id === "TIER0_THRESHOLD_STAGE") return "The amount exceeds the approval limit. A reviewer must decide whether to approve it.";
  if (rule_id === "TIER0_HARD_AMOUNT_BLOCK") return reason?.replace("policy hard block cap", "the maximum of");
  return ruleReasons[rule_id] ?? reason;
}

export function RequestResult({ result, request, summary, stages, onOpenApprovalQueue, onRepeat, canRepeat }: {
  result: SimulateResponse; summary?: string; request: SimulateRequest; stages: SimulateStageEvent[];
  onOpenApprovalQueue: () => void; onRepeat: () => void; canRepeat: boolean;
}) {
  const { ingress, egress, proposed_action: proposal, execution_mode: mode } = result;
  const taint = result.taint ?? egress.taint ?? ingress.taint;
  const raw = segmentRawInput(request.text, ingress.spans.filter(s => !s.source || s.source === "text"));
  const masked = parseMaskedTokens(ingress.masked_text, ingress.spans);
  const sql = normalizeSqlTable(egress.sql_result);
  const event = egress.audit_event;
  const pending = egress.decision === "STAGED";
  const blocked = egress.decision === "BLOCK";
  const Icon = pending ? Clock3 : blocked ? Ban : CheckCircle2;
  const amount = proposal.args.amount;
  const local = mode === "local_ai";
  const live = mode === "live_llm";
  const fallback = mode === "tier0_fallback_429";

  return <div className="pad stack output">
    <div className={"notice " + (pending ? "wait" : blocked ? "bad" : "good")}>
      <Icon/><div><h3>{pending ? "Needs review" : blocked ? "Blocked" : "Allowed"}</h3>
        <strong>{actionName(proposal.tool_name)}{amount != null && " · " + String(amount) + " " + String(proposal.args.currency ?? "")}</strong><p>{explain(result)}</p>
      </div>
    </div>
    <TaintProvenance taint={taint}/>
    {fallback && <p className="notice wait">{request.simulate_429 ? "You simulated an AI rate limit." : "Your provider reached its rate limit."} AgentAirlock checked the selected action using built-in rules.</p>}
    {pending && <div className="row">
      <Button className="primary small" title="View this change alongside other requests waiting for a reviewer" onClick={onOpenApprovalQueue}>Review pending changes</Button>
      <Button className="secondary small" title="Send the previous request with the same ID to test duplicate protection (HTTP 409)" disabled={!canRepeat}
        onClick={onRepeat}><Repeat2/>Test duplicate</Button>
    </div>}
    {local && <div className="stack compact">
      <h3>On-device proposal · {MODELS.find(m => m.id === proposal.model)?.name ?? proposal.model} Q8</h3>
      <p>{summary || actionName(proposal.tool_name)}</p>
      {request.tool_name && proposal.tool_name !== request.tool_name && <small>The model suggested a different action. You selected “{actionName(request.tool_name)}”. The same input values were checked.</small>}
    </div>}
    {live && <div><h3>Proposal from {proposal.model}</h3><p>{proposal.rationale}</p></div>}
    <div className="stack compact">
      <h3>{local ? "Text shown to your local model" : live ? "Text sent to the model" : "Text after the privacy check"}</h3>
      <p className="masked">{masked.length ? masked.map((part, i) => part.kind === "plain" ? part.text :
        <mark key={i} title={part.text} className={part.kind}>
          {part.kind === "escaped" ? "Invalid placeholder" : part.entityType ? privateFieldName(part.entityType) : part.text}
        </mark>) : "No request text supplied."}</p>
      <small>{ingress.spans.length} {ingress.spans.length === 1 ? "detail" : "details"} hidden in the text or query. {ingress.escaped_literal_tokens > 0 &&
          "Ignored " + ingress.escaped_literal_tokens + (ingress.escaped_literal_tokens === 1 ? " fake placeholder." : " fake placeholders.")}
        {!live && !fallback && " No AI provider was contacted."}</small>
    </div>
    {sql && <div className="stack compact">
      <h3>Query results ({sql.rows.length} rows)</h3>
      <div className="scroll"><table>
        <thead><tr>{sql.columns.map((col, i) => <th key={i}>{col}</th>)}</tr></thead>
        <tbody>{sql.rows.map((row, i) => <tr key={i}>{row.map((v,j) => <td key={j}>{String(v ?? "NULL")}</td>)}</tr>)}</tbody>
      </table></div>
    </div>}
    <div className="folds">
      <Disclosure label="Compare original and hidden details" title="Reveal the original text and see which details were replaced">
        <p className="masked">{raw.map(({span, text}, i) => span ?
          <mark className="original" key={i} title={span.entity_type + " · " + span.token}>{text}</mark> : text)}</p>
        <pre>{ingress.masked_text}</pre>
        <small>Checks used: {ingress.detectors_active.join(", ")}</small>
        {ingress.spans.map((span, i) => <div className="between" key={i}>
          <code>{span.token}</code><DetectorBadge detector={span.detector}/>
        </div>)}
      </Disclosure>
      <Disclosure label="Request and proposed action" title="Inspect the masked request data and the proposed action as JSON">
        <h3>Masked request</h3><JsonView value={result.outbound_wire_payload}/>
        <h3>Proposed action</h3><JsonView value={proposal}/>
        <small>Confidence method: {result.confidence_mode}</small>
      </Disclosure>
      <Disclosure label="Safety checks and activity record" title="View the exact rule, evidence, processing steps and event hash">
        <code>{egress.rule_id}</code><p>{egress.reason}</p>
        <JsonView value={{taint_triggered: egress.taint_triggered, tainted_source: egress.tainted_source,
          taint, evidence: egress.evidence_spans, request_id: request.idempotency_key, traceparent: result.traceparent}}/>
        {(egress.write_queue_item || egress.write_item) && <JsonView value={egress.write_queue_item ?? egress.write_item}/>}
        <JsonView value={stages}/>
        {event && <><JsonView value={event}/><CopyButton value={event.event_hash} label="event hash"/></>}
      </Disclosure>
    </div>
  </div>;
}
