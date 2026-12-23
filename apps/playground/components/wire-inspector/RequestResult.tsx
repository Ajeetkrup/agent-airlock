import type { ReactNode } from "react";
import { ArrowRight, Ban, CheckCircle2, Clock3, Repeat2, ShieldAlert, ShieldCheck } from "lucide-react";
import type {
  InjectionTrigger,
  PiiSpan,
  SimulateRequest,
  SimulateResponse,
  SimulateStageEvent,
} from "@/lib/types";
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

const TOKEN_OR_ESCAPED_RE = /(\[ESCAPED_TOKEN:[^\]]+\]|<[A-Z0-9_]+_[0-9a-f]{4,32}>)/g;

function isMlTrigger(trigger: InjectionTrigger): boolean {
  return trigger.code === "ONNX_PROMPT_INJECTION" || trigger.detector === "onnx_prompt_guard";
}

function renderMaskedParts(maskedText: string, spans: PiiSpan[], keyPrefix = "p"): ReactNode[] {
  const parts = parseMaskedTokens(maskedText, spans);
  return parts.map((part, idx) =>
    part.kind === "plain" ? (
      part.text
    ) : (
      <mark key={`${keyPrefix}-${idx}`} title={part.text} className={part.kind}>
        {part.kind === "escaped"
          ? "Invalid placeholder"
          : part.entityType
            ? privateFieldName(part.entityType)
            : part.text}
      </mark>
    ),
  );
}

interface HighlightInterval {
  start: number;
  end: number;
  labels: string[];
  isMlOnly: boolean;
}

function resolveTriggerIntervals(
  maskedText: string,
  triggers: InjectionTrigger[],
): HighlightInterval[] {
  if (!maskedText || !triggers.length) return [];

  const chars = Array.from(maskedText);
  const cpToUtf16 = new Array<number>(chars.length + 1);
  cpToUtf16[0] = 0;
  for (let i = 0; i < chars.length; i += 1) {
    cpToUtf16[i + 1] = cpToUtf16[i] + chars[i].length;
  }

  const atomicRanges: Array<[number, number]> = [];
  const tokRegex = new RegExp(TOKEN_OR_ESCAPED_RE.source, "g");
  let tokMatch: RegExpExecArray | null;
  while ((tokMatch = tokRegex.exec(maskedText)) !== null) {
    atomicRanges.push([tokMatch.index, tokMatch.index + tokMatch[0].length]);
  }

  const snapToAtomicTokens = (rawStart: number, rawEnd: number): [number, number] => {
    let s = rawStart;
    let e = rawEnd;
    for (const [ts, te] of atomicRanges) {
      if (s > ts && s < te) s = ts;
      if (e > ts && e < te) e = te;
    }
    return [s, e];
  };

  const rawIntervals: HighlightInterval[] = [];

  for (const trig of triggers) {
    const ml = isMlTrigger(trig);
    const label =
      ml && typeof trig.score === "number"
        ? `${trig.label} (${Math.round(trig.score * 100)}% risk)`
        : trig.label;
    let matchedRange: [number, number] | null = null;

    if (
      typeof trig.start === "number" &&
      typeof trig.end === "number" &&
      trig.start >= 0 &&
      trig.end > trig.start
    ) {
      if (trig.end <= chars.length) {
        const uStart = cpToUtf16[trig.start];
        const uEnd = cpToUtf16[trig.end];
        if (!trig.matched_text || maskedText.slice(uStart, uEnd) === trig.matched_text) {
          matchedRange = [uStart, uEnd];
        }
      }
      if (
        !matchedRange &&
        trig.end <= maskedText.length &&
        trig.matched_text &&
        maskedText.slice(trig.start, trig.end) === trig.matched_text
      ) {
        matchedRange = [trig.start, trig.end];
      }
    }

    if (!matchedRange && trig.matched_text) {
      const needle = trig.matched_text.toLowerCase();
      const hay = maskedText.toLowerCase();
      const idx = hay.indexOf(needle);
      if (idx !== -1) {
        matchedRange = [idx, idx + trig.matched_text.length];
      }
    }

    if (matchedRange) {
      const [s, e] = snapToAtomicTokens(matchedRange[0], matchedRange[1]);
      if (e > s) {
        rawIntervals.push({ start: s, end: e, labels: [label], isMlOnly: ml });
      }
    }
  }

  if (!rawIntervals.length) return [];
  rawIntervals.sort((a, b) => a.start - b.start || b.end - a.end);

  const merged: HighlightInterval[] = [rawIntervals[0]];
  for (let i = 1; i < rawIntervals.length; i += 1) {
    const prev = merged[merged.length - 1];
    const cur = rawIntervals[i];
    if (cur.start < prev.end) {
      prev.end = Math.max(prev.end, cur.end);
      for (const lbl of cur.labels) {
        if (!prev.labels.includes(lbl)) prev.labels.push(lbl);
      }
      prev.isMlOnly = prev.isMlOnly && cur.isMlOnly;
    } else {
      merged.push({ ...cur, labels: [...cur.labels] });
    }
  }
  return merged;
}

function renderHighlightedMaskedText(
  maskedText: string,
  spans: PiiSpan[],
  triggers: InjectionTrigger[],
): ReactNode {
  if (!maskedText) return null;
  const intervals = resolveTriggerIntervals(maskedText, triggers);
  if (!intervals.length) {
    return renderMaskedParts(maskedText, spans, "plain");
  }

  const out: ReactNode[] = [];
  let cursor = 0;
  intervals.forEach((iv, idx) => {
    if (iv.start > cursor) {
      out.push(...renderMaskedParts(maskedText.slice(cursor, iv.start), spans, `pre-${idx}`));
    }
    out.push(
      <mark
        key={`inj-${idx}`}
        className={"injection-mark" + (iv.isMlOnly ? " ml-only" : "")}
        title={iv.labels.join(" · ")}
      >
        {renderMaskedParts(maskedText.slice(iv.start, iv.end), spans, `in-${idx}`)}
      </mark>,
    );
    cursor = iv.end;
  });
  if (cursor < maskedText.length) {
    out.push(...renderMaskedParts(maskedText.slice(cursor), spans, "tail"));
  }
  return out;
}

function formatReadablePath(fieldPath: string): string {
  if (!fieldPath) return "";
  if (fieldPath === "request_text") return "request text";
  if (fieldPath === "sql_query") return "SQL query";
  const joinedMatch = fieldPath.match(/^rows\[(\d+)\]\s*\(joined columns\)$/);
  if (joinedMatch) {
    return `row ${Number(joinedMatch[1]) + 1} across combined columns`;
  }
  const colMatch = fieldPath.match(/^columns\.(.+)$/);
  if (colMatch) {
    return `column header “${colMatch[1]}”`;
  }
  return fieldPath
    .replace(/^rows\[(\d+)\]/, (_, n) => `row ${Number(n) + 1}`)
    .replace(/\[(\d+)\]/g, (_, n) => ` #${Number(n) + 1}`)
    .split(".")
    .map((seg) => seg.replaceAll("_", " "))
    .join(" → ");
}

function dedupeTriggers(triggers: InjectionTrigger[]): InjectionTrigger[] {
  const seen = new Set<string>();
  const specificCellKeys = new Set<string>();
  for (const t of triggers) {
    const rowCell = t.field_path.match(/^rows\[(\d+)\]\.[^()]+$/);
    if (rowCell) {
      specificCellKeys.add(`${rowCell[1]}|${t.code}|${t.matched_text}`);
    }
  }

  const out: InjectionTrigger[] = [];
  for (const t of triggers) {
    const joinedRow = t.field_path.match(/^rows\[(\d+)\]\s*\(joined columns\)$/);
    if (joinedRow && specificCellKeys.has(`${joinedRow[1]}|${t.code}|${t.matched_text}`)) {
      continue;
    }
    const key = `${t.field_path}|${t.code}|${t.matched_text}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(t);
  }
  return out;
}

function TriggerEvidenceList({
  triggers,
  spans,
  showFieldPath = true,
}: {
  triggers: InjectionTrigger[];
  spans: PiiSpan[];
  showFieldPath?: boolean;
}) {
  const deduped = dedupeTriggers(triggers);
  const detTriggers = deduped.filter((t) => !isMlTrigger(t));
  const mlTriggers = deduped.filter((t) => isMlTrigger(t));
  const toDisplay = detTriggers.length > 0 ? detTriggers : mlTriggers;
  if (!toDisplay.length) return null;

  return (
    <ul className="trigger-list" aria-label="Detected prompt-injection triggers">
      {toDisplay.map((trig, idx) => {
        const ml = isMlTrigger(trig);
        return (
          <li key={`${trig.field_path}-${trig.code}-${idx}`} className={"trigger-item" + (ml ? " ml-only" : "")}>
            <div className="trigger-head">
              <span className="row compact-chips">
                <span className="trigger-label">
                  {trig.label}
                  {typeof trig.score === "number" ? ` (${Math.round(trig.score * 100)}% confidence)` : ""}
                </span>
                {showFieldPath && trig.field_path && (
                  <code className="trigger-path">{trig.field_path}</code>
                )}
              </span>
              <DetectorBadge detector={trig.detector} />
            </div>
            {trig.matched_text && (
              <div className="trigger-phrase">
                <mark className={"injection-mark" + (ml ? " ml-only" : "")}>
                  {renderMaskedParts(trig.matched_text, spans, `trig-${idx}`)}
                </mark>
              </div>
            )}
          </li>
        );
      })}
    </ul>
  );
}

function pathHasFlaggedDescendant(
  prefix: string,
  triggers: InjectionTrigger[],
  highestRiskField?: string | null,
): boolean {
  const dot = `${prefix}.`;
  const bracket = `${prefix}[`;
  if (highestRiskField && (highestRiskField.startsWith(dot) || highestRiskField.startsWith(bracket))) {
    return true;
  }
  return triggers.some((t) => t.field_path.startsWith(dot) || t.field_path.startsWith(bracket));
}

function StructuredToolOutput({
  data,
  spans,
  triggers,
  highestRiskField,
  pathPrefix = "",
}: {
  data: Record<string, unknown>;
  spans: PiiSpan[];
  triggers: InjectionTrigger[];
  highestRiskField?: string | null;
  pathPrefix?: string;
}) {
  return (
    <dl className="change-summary">
      {Object.entries(data).map(([key, value]) => {
        const currentPath = pathPrefix ? `${pathPrefix}.${key}` : key;
        const fieldTriggers = triggers.filter((t) => t.field_path === currentPath);
        const detFieldTriggers = fieldTriggers.filter((t) => !isMlTrigger(t));
        const isFlaggedLeaf = fieldTriggers.length > 0 || highestRiskField === currentPath;
        const hasDescendantFlag =
          !isFlaggedLeaf && pathHasFlaggedDescendant(currentPath, triggers, highestRiskField);

        let renderedValue: ReactNode;
        if (typeof value === "string") {
          if (detFieldTriggers.length > 0) {
            renderedValue = renderHighlightedMaskedText(value, spans, detFieldTriggers);
          } else if (isFlaggedLeaf && value.trim()) {
            renderedValue = (
              <mark className="injection-mark ml-only" title="Highest-risk ML field">
                {renderMaskedParts(value, spans, currentPath)}
              </mark>
            );
          } else {
            renderedValue = value ? renderMaskedParts(value, spans, currentPath) : "—";
          }
        } else if (Array.isArray(value)) {
          if (value.length === 0) {
            renderedValue = "None";
          } else {
            renderedValue = (
              <div className="nested-list">
                {value.map((item, idx) => {
                  const itemPath = `${currentPath}[${idx}]`;
                  const itemDirectTriggers = triggers.filter((t) => t.field_path === itemPath);
                  const itemDetTriggers = itemDirectTriggers.filter((t) => !isMlTrigger(t));
                  const itemIsFlagged =
                    itemDirectTriggers.length > 0 ||
                    highestRiskField === itemPath ||
                    pathHasFlaggedDescendant(itemPath, triggers, highestRiskField);

                  if (item && typeof item === "object" && !Array.isArray(item)) {
                    return (
                      <div
                        key={itemPath}
                        className={"nested-record" + (itemIsFlagged ? " has-flagged" : "")}
                      >
                        <small>
                          {key.replaceAll("_", " ")} #{idx + 1}
                        </small>
                        <StructuredToolOutput
                          data={item as Record<string, unknown>}
                          spans={spans}
                          triggers={triggers}
                          highestRiskField={highestRiskField}
                          pathPrefix={itemPath}
                        />
                      </div>
                    );
                  }
                  if (typeof item === "string") {
                    return (
                      <div
                        key={itemPath}
                        className={"nested-record" + (itemIsFlagged ? " has-flagged" : "")}
                      >
                        {itemDetTriggers.length > 0 ? (
                          renderHighlightedMaskedText(item, spans, itemDetTriggers)
                        ) : itemIsFlagged && item.trim() ? (
                          <mark className="injection-mark ml-only" title="Highest-risk ML field">
                            {renderMaskedParts(item, spans, itemPath)}
                          </mark>
                        ) : (
                          renderMaskedParts(item, spans, itemPath)
                        )}
                      </div>
                    );
                  }
                  return <div key={itemPath}>{String(item ?? "—")}</div>;
                })}
              </div>
            );
          }
        } else if (value && typeof value === "object") {
          renderedValue = (
            <div className={"nested-record" + (hasDescendantFlag ? " has-flagged" : "")}>
              <StructuredToolOutput
                data={value as Record<string, unknown>}
                spans={spans}
                triggers={triggers}
                highestRiskField={highestRiskField}
                pathPrefix={currentPath}
              />
            </div>
          );
        } else {
          renderedValue = String(value ?? "—");
        }

        return (
          <div key={currentPath} className={isFlaggedLeaf ? "flagged-field" : undefined}>
            <dt>
              {key.replaceAll("_", " ")}
              {isFlaggedLeaf && <span className="flagged-tag">Flagged</span>}
            </dt>
            <dd>{renderedValue}</dd>
          </div>
        );
      })}
    </dl>
  );
}

function HighlightedSqlTable({
  sql,
  spans,
  triggers,
  highestRiskField,
}: {
  sql: { columns: string[]; rows: unknown[][] };
  spans: PiiSpan[];
  triggers: InjectionTrigger[];
  highestRiskField?: string | null;
}) {
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            {sql.columns.map((col, colIdx) => {
              const colPath = `columns.${col}`;
              const colTriggers = triggers.filter((t) => t.field_path === colPath);
              const detColTriggers = colTriggers.filter((t) => !isMlTrigger(t));
              const isFlaggedCol = colTriggers.length > 0 || highestRiskField === colPath;
              return (
                <th key={`${col}-${colIdx}`} className={isFlaggedCol ? "flagged-cell" : undefined}>
                  {detColTriggers.length > 0 ? (
                    renderHighlightedMaskedText(col, spans, detColTriggers)
                  ) : isFlaggedCol ? (
                    <mark className="injection-mark ml-only" title="Flagged column header">
                      {col}
                    </mark>
                  ) : (
                    col
                  )}
                </th>
              );
            })}
          </tr>
        </thead>
        <tbody>
          {sql.rows.map((row, rowIdx) => {
            const joinedPath = `rows[${rowIdx}] (joined columns)`;
            const joinedTriggers = triggers.filter((t) => t.field_path === joinedPath);
            const detJoinedTriggers = joinedTriggers.filter((t) => !isMlTrigger(t));
            const isJoinedFlagged = joinedTriggers.length > 0 || highestRiskField === joinedPath;
            const rowHasFlag =
              isJoinedFlagged ||
              sql.columns.some((col) => {
                const cp = `rows[${rowIdx}].${col}`;
                return highestRiskField === cp || triggers.some((t) => t.field_path === cp);
              });

            return (
              <tr key={rowIdx} className={rowHasFlag ? "flagged-row" : undefined}>
                {row.map((val, colIdx) => {
                  const col = sql.columns[colIdx] ?? String(colIdx);
                  const cellPath = `rows[${rowIdx}].${col}`;
                  const cellTriggers = triggers.filter((t) => t.field_path === cellPath);
                  const detCellTriggers = cellTriggers.filter((t) => !isMlTrigger(t));
                  const isCellFlagged = cellTriggers.length > 0 || highestRiskField === cellPath;
                  const text = String(val ?? "NULL");

                  if (typeof val !== "string") {
                    return <td key={colIdx}>{text}</td>;
                  }

                  const joinedSubstringTriggers = detJoinedTriggers.filter(
                    (t) => t.matched_text && text.toLowerCase().includes(t.matched_text.toLowerCase()),
                  );
                  const activeDetTriggers =
                    detCellTriggers.length > 0 ? detCellTriggers : joinedSubstringTriggers;
                  const partOfSplitPhrase =
                    !activeDetTriggers.length &&
                    Boolean(text.trim()) &&
                    detJoinedTriggers.some(
                      (t) =>
                        t.matched_text &&
                        t.matched_text.toLowerCase().includes(text.trim().toLowerCase()),
                    );

                  return (
                    <td
                      key={colIdx}
                      className={
                        isCellFlagged || activeDetTriggers.length > 0 || partOfSplitPhrase
                          ? "flagged-cell"
                          : undefined
                      }
                    >
                      {activeDetTriggers.length > 0 ? (
                        renderHighlightedMaskedText(text, spans, activeDetTriggers)
                      ) : partOfSplitPhrase ? (
                        <mark
                          className="injection-mark"
                          title="Cross-column prompt-injection phrase"
                        >
                          {renderMaskedParts(text, spans, cellPath)}
                        </mark>
                      ) : isCellFlagged || (isJoinedFlagged && Boolean(text.trim())) ? (
                        <mark className="injection-mark ml-only" title="Highest-risk ML cell">
                          {renderMaskedParts(text, spans, cellPath)}
                        </mark>
                      ) : (
                        renderMaskedParts(text, spans, cellPath)
                      )}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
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
  TOOL_OUTPUT_INJECTION_BLOCK: "The tool output contained hidden instructions and was withheld to protect this session.",
  TOOL_OUTPUT_SIZE_EXCEEDED: "The tool output exceeded the size limit (up to 8,192 characters per value and 65,536 characters total) and was withheld.",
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

function isInheritedOnlyTaint(result: SimulateResponse): boolean {
  const taint = result.taint ?? result.egress.taint ?? result.ingress.taint;
  if (!taint) return false;
  if (taint.reasons?.length) {
    return taint.reasons.every((r) => r.origin === "session_inherited");
  }
  return Boolean(
    taint.session_inherited &&
    !taint.manual_flag &&
    !taint.source_tainted &&
    !taint.content_tainted &&
    !taint.tool_output_tainted,
  );
}

function explain(result: SimulateResponse) {
  const { rule_id, reason } = result.egress;
  const triggers = summarizeTriggers(result);
  const inheritedOnly = isInheritedOnlyTaint(result);
  if (rule_id === "TAINT_DESTRUCTIVE_BLOCK" && triggers) {
    return inheritedOnly
      ? `This action was blocked because this session is restricted (${triggers}).`
      : `This action was blocked because the input was flagged as untrusted (${triggers}).`;
  }
  if (rule_id === "TAINT_BOUNDED_STAGE" && triggers) {
    return inheritedOnly
      ? `A person must review this change because this session is restricted (${triggers}).`
      : `A person must review this change because the input was flagged as untrusted (${triggers}).`;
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
  const inputTriggers = ingress.injection_triggers ?? [];
  const textInputTriggers = inputTriggers.filter((t) => t.source === "text");
  const detTextInputTriggers = textInputTriggers.filter((t) => !isMlTrigger(t));
  const mlTextInputTriggers = textInputTriggers.filter((t) => isMlTrigger(t));
  const activeTextInputTriggers =
    detTextInputTriggers.length > 0 ? detTextInputTriggers : mlTextInputTriggers;
  const nonTextInputTriggers = inputTriggers.filter(
    (t) => t.source === "args" || t.source === "sql_query",
  );
  const sql = normalizeSqlTable(egress.sql_result);
  const toolResult =
    egress.decision === "ALLOW" && egress.tool_result && Object.keys(egress.tool_result).length > 0
      ? egress.tool_result
      : null;
  const outputScan = egress.output_scan ?? null;
  const outputSpans = outputScan?.spans ?? [];
  const outputTriggers = outputScan?.injection_triggers ?? [];
  const withheldPreview = outputScan?.withheld_preview ?? null;
  const withheldSql =
    withheldPreview?.kind === "sql" ? normalizeSqlTable(withheldPreview.sql_result) : null;
  const withheldTool =
    withheldPreview?.kind === "tool" &&
    withheldPreview.tool_result &&
    Object.keys(withheldPreview.tool_result).length > 0
      ? withheldPreview.tool_result
      : null;
  const primaryOutputField =
    outputScan?.highest_risk_field || outputTriggers[0]?.field_path || null;
  const outputDetectors = Array.from(new Set(outputScan?.content_detectors_active ?? []));
  const outputMaskedCount = outputScan ? (outputScan.masked_span_count || outputSpans.length) : 0;
  const outputRiskPct =
    typeof outputScan?.content_score === "number" ? Math.round(outputScan.content_score * 100) : null;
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
        {outputScan && (
          <div className="lifecycle-trail" aria-label="Request and response check stages">
            <span className="status good">
              <CheckCircle2 size={13} />
              {outputScan.output_withheld
                ? "1. Request check: Allowed (tool ran)"
                : "1. Request check: Allowed"}
            </span>
            <ArrowRight size={14} className="lifecycle-arrow" aria-hidden="true" />
            {outputScan.output_withheld ? (
              <span className="status bad">
                <Ban size={13} />
                2. Response check: Blocked &amp; withheld
              </span>
            ) : outputScan.session_tainted_by_output ? (
              <span className="status wait">
                <ShieldAlert size={13} />
                2. Response check: Allowed (session restricted)
              </span>
            ) : (
              <span className="status good">
                <ShieldCheck size={13} />
                2. Response check: Verified
              </span>
            )}
          </div>
        )}
      </div>
    </div>
    <TaintProvenance
      taint={taint}
      highestRiskField={ingress.highest_risk_field}
      inputTriggers={inputTriggers}
    />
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
      <p className="masked">
        {ingress.masked_text
          ? renderHighlightedMaskedText(ingress.masked_text, ingress.spans, activeTextInputTriggers)
          : "No request text supplied."}
      </p>
      <small>
        {ingress.spans.length} {ingress.spans.length === 1 ? "detail" : "details"} hidden in the text or query.{" "}
        {ingress.escaped_literal_tokens > 0 &&
          "Ignored " +
            ingress.escaped_literal_tokens +
            (ingress.escaped_literal_tokens === 1 ? " fake placeholder. " : " fake placeholders. ")}
        {detTextInputTriggers.length > 0 &&
          `${detTextInputTriggers.length} risky instruction ${detTextInputTriggers.length === 1 ? "phrase" : "phrases"} highlighted. `}
        {detTextInputTriggers.length === 0 &&
          mlTextInputTriggers.length > 0 &&
          "Highest-risk instruction segment highlighted. "}
        {!live && !fallback && "No AI provider was contacted."}
      </small>
      {nonTextInputTriggers.length > 0 && (
        <TriggerEvidenceList triggers={nonTextInputTriggers} spans={ingress.spans} showFieldPath />
      )}
    </div>
    {outputScan && (
      <div
        className={
          "provenance " +
          (outputScan.output_withheld
            ? "withheld"
            : outputScan.session_tainted_by_output || outputScan.action_taken === "taint_only"
              ? "untrusted"
              : "trusted")
        }
        aria-label="Output check"
      >
        <div className="provenance-head">
          <span className="provenance-title">
            {outputScan.output_withheld ? (
              <Ban size={16} />
            ) : outputScan.session_tainted_by_output || outputScan.action_taken === "taint_only" ? (
              <ShieldAlert size={16} />
            ) : (
              <ShieldCheck size={16} />
            )}
            Output check
          </span>
          <div className="provenance-meta">
            <span className="provenance-source">
              {outputScan.output_withheld
                ? "Blocked · Output withheld"
                : outputScan.action_taken === "taint_only" || outputScan.session_tainted_by_output
                  ? "Allowed · Session restricted"
                  : "Allowed · Output verified"}
            </span>
            {outputRiskPct !== null && (
              <span className="provenance-score" title="Tool output prompt-injection risk score">
                {outputRiskPct}% injection risk
              </span>
            )}
          </div>
        </div>
        <small>
          Scanned {outputScan.scanned_cells.toLocaleString()}{" "}
          {outputScan.scanned_cells === 1 ? "cell" : "cells"} ({outputScan.total_chars.toLocaleString()}{" "}
          {outputScan.total_chars === 1 ? "character" : "characters"}).
          {outputScan.output_withheld
            ? " Unsafe tool output was withheld."
            : outputMaskedCount > 0
              ? ` ${outputMaskedCount} ${outputMaskedCount === 1 ? "detail" : "details"} hidden in tool output.`
              : " No private details detected in tool output."}
          {outputScan.escaped_literal_tokens > 0 &&
            ` Ignored ${outputScan.escaped_literal_tokens} fake ${outputScan.escaped_literal_tokens === 1 ? "placeholder" : "placeholders"} in tool output.`}
        </small>
        {outputScan.content_tainted && primaryOutputField && (
          <div className="flagged-location">
            <strong>Flagged in:</strong>
            <code>{primaryOutputField}</code>
            <span className="flagged-readable">({formatReadablePath(primaryOutputField)})</span>
            {typeof outputScan.highest_risk_score === "number" && (
              <span className="provenance-score" title="Highest single-field ONNX prompt-injection score">
                {Math.round(outputScan.highest_risk_score * 100)}% field risk
              </span>
            )}
          </div>
        )}
        {outputScan.content_tainted && outputTriggers.length > 0 && (
          <TriggerEvidenceList
            triggers={outputTriggers}
            spans={outputSpans}
            showFieldPath={
              outputTriggers.some((t) => t.field_path && t.field_path !== primaryOutputField)
            }
          />
        )}
        {outputScan.content_tainted && outputDetectors.length > 0 && (
          <div className="row compact-chips">
            <small>Checks triggered:</small>
            {outputDetectors.map((det) => (
              <DetectorBadge key={det} detector={det} />
            ))}
          </div>
        )}
        {outputSpans.length > 0 && (
          <div className="stack compact">
            {outputSpans.map((span, i) => (
              <div className="between" key={`${span.token}-${i}`}>
                <span className="row compact-chips">
                  <code>{span.token}</code>
                  <span>{privateFieldName(span.entity_type)}</span>
                </span>
                <DetectorBadge detector={span.detector} />
              </div>
            ))}
          </div>
        )}
        {outputScan.output_withheld && (withheldTool || withheldSql) && (
          <div className="withheld-disclosure">
            <Disclosure
              label="View withheld tool output (blocked before reaching AI)"
              title="Inspect the PII-masked tool output that Airlock blocked before it could reach any AI model or MCP client"
            >
              <small>
                Personal details were masked for safe inspection here. This payload was blocked before reaching any AI model or MCP client.
              </small>
              <div className="withheld-box">
                {withheldTool && (
                  <StructuredToolOutput
                    data={withheldTool}
                    spans={outputSpans}
                    triggers={outputTriggers}
                    highestRiskField={outputScan.highest_risk_field}
                  />
                )}
                {withheldSql && (
                  <HighlightedSqlTable
                    sql={withheldSql}
                    spans={outputSpans}
                    triggers={outputTriggers}
                    highestRiskField={outputScan.highest_risk_field}
                  />
                )}
              </div>
            </Disclosure>
          </div>
        )}
      </div>
    )}
    {sql && (
      <div className="stack compact">
        <h3>Query results ({sql.rows.length} rows)</h3>
        <HighlightedSqlTable
          sql={sql}
          spans={outputSpans}
          triggers={outputTriggers}
          highestRiskField={outputScan?.highest_risk_field}
        />
      </div>
    )}
    {toolResult && (
      <div className="stack compact">
        <h3>Tool output</h3>
        <StructuredToolOutput
          data={toolResult}
          spans={outputSpans}
          triggers={outputTriggers}
          highestRiskField={outputScan?.highest_risk_field}
        />
      </div>
    )}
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
          taint, output_scan: outputScan, evidence: egress.evidence_spans, request_id: request.idempotency_key, traceparent: result.traceparent}}/>
        {(egress.write_queue_item || egress.write_item) && <JsonView value={egress.write_queue_item ?? egress.write_item}/>}
        <JsonView value={stages}/>
        {event && <><JsonView value={event}/><CopyButton value={event.event_hash} label="event hash"/></>}
      </Disclosure>
    </div>
  </div>;
}
