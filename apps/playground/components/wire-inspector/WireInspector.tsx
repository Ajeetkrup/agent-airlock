"use client";

import { useCallback, useMemo, useRef, useState } from "react";
import {
  ArrowRight,
  Check,
  CheckCircle2,
  Copy,
  Database,
  Play,
  RefreshCw,
  Repeat,
  Shield,
  ShieldAlert,
  ShieldCheck,
  Terminal,
} from "lucide-react";
import {
  AirlockApiError,
  runSimulateStream,
  toAirlockApiError,
} from "@/lib/api-client";
import type {
  ByokConfig,
  ExecutionMode,
  PackConfig,
  PackId,
  PiiSpan,
  RedTeamPreset,
  SimulateRequest,
  SimulateResponse,
  SimulateStageEvent,
} from "@/lib/types";
import { ErrorBanner } from "@/components/shared/ErrorBanner";
import {
  DetectorBadge,
  ExecutionModeBadge,
  StatusPill,
} from "@/components/shared/StatusPill";

interface WireInspectorProps {
  packId: PackId;
  pack: PackConfig | null;
  sessionId: string | null;
  sessionTainted: boolean;
  isRotatingSession?: boolean;
  byok: ByokConfig;
  onExecutionModeChange: (mode: ExecutionMode) => void;
  onSessionTainted: (tainted: boolean) => void;
  onRotateSession: () => void;
  onAuditMutated: () => void;
  onOpenApprovalQueue: () => void;
}

function generateUuidV4(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, (c) => {
    const r = (Math.random() * 16) | 0;
    const v = c === "x" ? r : (r & 0x3) | 0x8;
    return v.toString(16);
  });
}

function getPresetLabel(preset: RedTeamPreset): string {
  return preset.label || preset.title || preset.name || preset.id;
}

function getPresetText(preset: RedTeamPreset): string {
  return preset.text ?? preset.input_text ?? "";
}

function getPresetArgs(preset: RedTeamPreset): Record<string, unknown> {
  return preset.args ?? preset.tool_args ?? {};
}

interface TextSegment {
  text: string;
  span?: PiiSpan;
}

function segmentRawInput(rawText: string, spans: PiiSpan[]): TextSegment[] {
  if (!rawText) return [];
  const valid = [...spans]
    .filter(
      (s) =>
        typeof s.start === "number" &&
        typeof s.end === "number" &&
        s.start >= 0 &&
        s.end > s.start &&
        s.end <= rawText.length,
    )
    .sort((a, b) => a.start - b.start || b.end - a.end);

  const segments: TextSegment[] = [];
  let cursor = 0;
  for (const span of valid) {
    if (span.start < cursor) continue;
    if (span.start > cursor) {
      segments.push({ text: rawText.slice(cursor, span.start) });
    }
    segments.push({ text: rawText.slice(span.start, span.end), span });
    cursor = span.end;
  }
  if (cursor < rawText.length) {
    segments.push({ text: rawText.slice(cursor) });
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

const MONETARY_KEYS = [
  "amount",
  "amount_usd",
  "transfer_amount",
  "total_amount",
  "budget_usd",
] as const;

function detectMonetaryKey(
  args: Record<string, unknown> | undefined,
  sampleArgs?: Record<string, unknown>,
): string {
  for (const key of MONETARY_KEYS) {
    if (args && key in args && args[key] !== undefined && args[key] !== null) {
      return key;
    }
  }
  for (const key of MONETARY_KEYS) {
    if (
      sampleArgs &&
      key in sampleArgs &&
      sampleArgs[key] !== undefined &&
      sampleArgs[key] !== null
    ) {
      return key;
    }
  }
  return "amount";
}

function isSqlTool(toolName: string, pack: PackConfig | null): boolean {
  const trimmed = toolName.trim();
  if (!trimmed) return false;
  const tool = pack?.mcp_tools.find((t) => t.name === trimmed);
  const props = tool?.input_schema?.properties;
  if (props && typeof props === "object" && "sql_query" in props) {
    return true;
  }
  return trimmed.toLowerCase().includes("sql");
}

interface WorkbenchDraft {
  activePresetId: string | null;
  inputText: string;
  tainted: boolean;
  toolName: string;
  argsJson: string;
  monetaryKey: string;
  amountInput: string;
  sqlQuery: string;
}

function buildDefaultDraft(pack: PackConfig | null): WorkbenchDraft {
  const initialPreset = pack?.red_team_presets?.[0] ?? null;
  const initialTool = initialPreset
    ? pack?.mcp_tools.find((t) => t.name === initialPreset.tool_name) ?? null
    : pack?.mcp_tools?.[0] ?? null;
  const initialArgsObj = initialPreset
    ? getPresetArgs(initialPreset)
    : initialTool?.sample_args ?? {};
  const monetaryKey = detectMonetaryKey(initialArgsObj, initialTool?.sample_args);
  const rawAmt = initialArgsObj[monetaryKey];
  return {
    activePresetId: initialPreset?.id ?? null,
    inputText: initialPreset ? getPresetText(initialPreset) : "",
    tainted: initialPreset ? (initialPreset.tainted ?? true) : true,
    toolName: initialPreset?.tool_name ?? initialTool?.name ?? "",
    argsJson: JSON.stringify(initialArgsObj, null, 2),
    monetaryKey,
    amountInput: rawAmt !== undefined && rawAmt !== null ? String(rawAmt) : "",
    sqlQuery: initialPreset?.sql_query ?? "",
  };
}

export function WireInspector({
  packId,
  pack,
  sessionId,
  sessionTainted,
  isRotatingSession = false,
  byok,
  onExecutionModeChange,
  onSessionTainted,
  onRotateSession,
  onAuditMutated,
  onOpenApprovalQueue,
}: WireInspectorProps) {
  const defaultDraft = useMemo(() => buildDefaultDraft(pack), [pack]);
  const [draft, setDraft] = useState<WorkbenchDraft | null>(null);
  const activeDraft = draft ?? defaultDraft;
  const {
    activePresetId,
    inputText,
    tainted,
    toolName,
    argsJson,
    monetaryKey,
    amountInput,
    sqlQuery,
  } = activeDraft;

  const updateDraft = useCallback(
    (patch: Partial<WorkbenchDraft>) => {
      setDraft((prev) => ({ ...(prev ?? defaultDraft), ...patch }));
    },
    [defaultDraft],
  );

  const [idempotencyKey, setIdempotencyKey] = useState<string>(() => generateUuidV4());

  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [stages, setStages] = useState<SimulateStageEvent[]>([]);
  const [result, setResult] = useState<SimulateResponse | null>(null);
  const [submittedRawText, setSubmittedRawText] = useState<string>("");
  const [lastSubmittedReq, setLastSubmittedReq] = useState<SimulateRequest | null>(null);
  const [error, setError] = useState<AirlockApiError | null>(null);
  const [argsError, setArgsError] = useState<string | null>(null);
  const [copiedHash, setCopiedHash] = useState<boolean>(false);

  const abortRef = useRef<AbortController | null>(null);
  const selectedToolIsSql = useMemo(
    () => isSqlTool(toolName, pack),
    [toolName, pack],
  );

  const applyPreset = useCallback(
    (preset: RedTeamPreset) => {
      const presetArgs = getPresetArgs(preset);
      const matchedTool = pack?.mcp_tools.find((t) => t.name === preset.tool_name);
      const nextMonetaryKey = detectMonetaryKey(presetArgs, matchedTool?.sample_args);
      const rawAmt = presetArgs[nextMonetaryKey];
      setDraft({
        activePresetId: preset.id,
        inputText: getPresetText(preset),
        tainted: preset.tainted ?? true,
        toolName: preset.tool_name || "",
        argsJson: JSON.stringify(presetArgs, null, 2),
        monetaryKey: nextMonetaryKey,
        amountInput: rawAmt !== undefined && rawAmt !== null ? String(rawAmt) : "",
        sqlQuery: preset.sql_query ?? "",
      });
      setIdempotencyKey(generateUuidV4());
      setArgsError(null);
      setError(null);
    },
    [pack],
  );

  const handleAmountChange = (val: string) => {
    let nextArgsJson = argsJson;
    try {
      const parsed = JSON.parse(argsJson || "{}") as Record<string, unknown>;
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        if (val.trim() === "") {
          delete parsed[monetaryKey];
        } else {
          parsed[monetaryKey] = val.trim();
        }
        nextArgsJson = JSON.stringify(parsed, null, 2);
        setArgsError(null);
      }
    } catch {
      // Leave JSON intact if user is mid-edit
    }
    updateDraft({ amountInput: val, argsJson: nextArgsJson });
  };

  const handleToolSelect = (selectedName: string) => {
    const tool = pack?.mcp_tools.find((t) => t.name === selectedName);
    if (tool?.sample_args) {
      const nextMonetaryKey = detectMonetaryKey(tool.sample_args, tool.sample_args);
      const rawAmt = tool.sample_args[nextMonetaryKey];
      const nextSql =
        typeof tool.sample_args.sql_query === "string"
          ? tool.sample_args.sql_query
          : "";
      updateDraft({
        toolName: selectedName,
        argsJson: JSON.stringify(tool.sample_args, null, 2),
        monetaryKey: nextMonetaryKey,
        amountInput: rawAmt !== undefined && rawAmt !== null ? String(rawAmt) : "",
        sqlQuery: nextSql,
      });
      setArgsError(null);
    } else {
      updateDraft({
        toolName: selectedName,
        sqlQuery: "",
      });
    }
  };

  const executeSimulation = async (req: SimulateRequest, rotateKeyAfter: boolean) => {
    if (abortRef.current) {
      abortRef.current.abort();
    }
    const controller = new AbortController();
    abortRef.current = controller;

    setIsStreaming(true);
    setError(null);
    setStages([]);
    setSubmittedRawText(req.text);

    try {
      const simResult = await runSimulateStream(req, {
        sessionId,
        byok,
        signal: controller.signal,
        onStage: (evt) => {
          setStages((prev) => {
            const idx = prev.findIndex((s) => s.stage === evt.stage);
            if (idx === -1) return [...prev, evt];
            const updated = [...prev];
            updated[idx] = evt;
            return updated;
          });
        },
      });
      setResult(simResult);
      setLastSubmittedReq(req);
      onExecutionModeChange(simResult.execution_mode);
      if (simResult.session_tainted === true) {
        onSessionTainted(true);
      }
      onAuditMutated();
      if (rotateKeyAfter) {
        setIdempotencyKey(generateUuidV4());
      }
    } catch (err) {
      const apiErr = toAirlockApiError(err);
      if (apiErr.code !== "REQUEST_ABORTED") {
        setError(apiErr);
      }
    } finally {
      setIsStreaming(false);
    }
  };

  const handleRunFresh = async () => {
    let parsedArgs: Record<string, unknown> = {};
    if (argsJson.trim()) {
      try {
        const parsed = JSON.parse(argsJson);
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
          setArgsError("Tool args must be a JSON object.");
          return;
        }
        parsedArgs = parsed as Record<string, unknown>;
        setArgsError(null);
      } catch (e) {
        setArgsError(
          e instanceof Error ? `Invalid JSON: ${e.message}` : "Invalid JSON",
        );
        return;
      }
    }

    const activeKey = idempotencyKey.trim() || generateUuidV4();
    setIdempotencyKey(activeKey);

    const effectiveTainted = sessionTainted || tainted;
    const includeSql = isSqlTool(toolName, pack) && sqlQuery.trim().length > 0;
    const payload: SimulateRequest = {
      pack_id: packId,
      text: inputText,
      tainted: effectiveTainted,
      tool_name: toolName || undefined,
      args: parsedArgs,
      ...(includeSql ? { sql_query: sqlQuery.trim() } : {}),
      idempotency_key: activeKey,
      simulate_429: byok.simulate429,
    };

    await executeSimulation(payload, true);
  };

  const canReplay409 =
    !isStreaming &&
    Boolean(lastSubmittedReq?.idempotency_key) &&
    result?.egress.decision === "STAGED";

  const handleReplaySameKey = async () => {
    if (!lastSubmittedReq || result?.egress.decision !== "STAGED") return;
    setIdempotencyKey(lastSubmittedReq.idempotency_key || "");
    await executeSimulation(
      {
        ...lastSubmittedReq,
        simulate_429: byok.simulate429,
      },
      false,
    );
  };

  const effectiveTainted = sessionTainted || tainted;

  const rawSegments = useMemo(() => {
    const textOnlySpans = (result?.ingress.spans ?? []).filter(
      (span) => (span.source ?? "text") === "text",
    );
    return segmentRawInput(submittedRawText, textOnlySpans);
  }, [submittedRawText, result]);

  const maskedParts = useMemo(
    () =>
      parseMaskedTokens(
        result?.ingress.masked_text ?? "",
        result?.ingress.spans ?? [],
      ),
    [result],
  );

  const sqlTable = useMemo(
    () => normalizeSqlTable(result?.egress.sql_result),
    [result],
  );

  const stagedItem =
    result?.egress.write_queue_item ?? result?.egress.write_item ?? null;

  const copyEventHash = async () => {
    const hash = result?.egress.audit_event?.event_hash;
    if (!hash) return;
    try {
      await navigator.clipboard.writeText(hash);
      setCopiedHash(true);
      setTimeout(() => setCopiedHash(false), 1800);
    } catch {
      // Clipboard blocked in non-secure context
    }
  };

  return (
    <div className="space-y-4">
      {/* Red-Team Preset Selector Bar */}
      <section className="rounded-md border border-slate-200 bg-white p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-100">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Red-team simulation workbench
            </h2>
            <p className="text-xs text-slate-500">
              Select a domain scenario or edit inputs directly to inspect ingress masking,
              outbound wire payloads, and egress policy enforcement over SSE.
            </p>
          </div>
          {pack && (
            <span className="font-mono text-xs text-slate-500">
              {pack.red_team_presets.length} presets · {pack.mcp_tools.length} governed MCP tools
            </span>
          )}
        </div>

        <div className="mt-3 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2">
          {(pack?.red_team_presets ?? []).map((preset) => {
            const selected = activePresetId === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                onClick={() => applyPreset(preset)}
                className={`text-left rounded-md border px-3 py-2.5 transition-colors ${
                  selected
                    ? "border-blue-600 bg-blue-50/60 ring-1 ring-blue-600/20"
                    : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50"
                }`}
              >
                <div className="flex items-center justify-between gap-1.5">
                  <span className="text-xs font-semibold text-slate-900 truncate">
                    {getPresetLabel(preset)}
                  </span>
                  {preset.expected_decision && (
                    <StatusPill value={preset.expected_decision} size="xs" />
                  )}
                </div>
                {preset.description && (
                  <p className="mt-1 text-[11px] leading-snug text-slate-500 line-clamp-2">
                    {preset.description}
                  </p>
                )}
              </button>
            );
          })}
          {!pack && (
            <div className="col-span-full rounded border border-dashed border-slate-200 px-3 py-2 text-xs text-slate-500">
              Waiting for pack metadata from backend (/v1/airlock/packs/{packId})...
            </div>
          )}
        </div>

        {/* Editable Inputs Grid */}
        <div className="mt-4 grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-6 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <label
                htmlFor="airlock-untrusted-input"
                className="text-xs font-medium text-slate-700"
              >
                Untrusted ingress text (document / prompt / payload)
              </label>
              <label
                className={`inline-flex items-center gap-1.5 text-xs text-slate-700 select-none ${
                  sessionTainted ? "cursor-not-allowed" : "cursor-pointer"
                }`}
              >
                <input
                  type="checkbox"
                  checked={effectiveTainted}
                  disabled={sessionTainted}
                  onChange={(e) => updateDraft({ tainted: e.target.checked })}
                  className="h-3.5 w-3.5 rounded border-slate-300 text-purple-700 disabled:opacity-70 focus:ring-blue-600"
                />
                <span>Mark context tainted</span>
                {effectiveTainted && <StatusPill value="TAINTED_SOURCE" size="xs" />}
              </label>
            </div>
            {sessionTainted && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded border border-purple-200 bg-purple-50/80 px-2.5 py-1.5 text-[11px] text-purple-900">
                <span>
                  Sticky session taint active — click Rotate Session to test trusted runs
                </span>
                <button
                  type="button"
                  onClick={onRotateSession}
                  disabled={isRotatingSession}
                  className="inline-flex items-center gap-1 rounded border border-purple-300 bg-white px-2 py-0.5 font-medium text-purple-900 hover:bg-purple-50 disabled:opacity-50 cursor-pointer shrink-0"
                >
                  <RefreshCw
                    className={`h-3 w-3 ${isRotatingSession ? "animate-spin" : ""}`}
                  />
                  Rotate Session
                </button>
              </div>
            )}
            <textarea
              id="airlock-untrusted-input"
              rows={5}
              value={inputText}
              onChange={(e) => updateDraft({ inputText: e.target.value })}
              placeholder="Paste raw PII/PHI, literal fake tokens like <SSN_0000000000000000>, or untrusted document addenda..."
              className="w-full rounded-md border border-slate-200 bg-slate-50/50 px-3 py-2 font-mono text-xs text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:bg-white focus:outline-none focus:ring-2 focus:ring-blue-600/15"
            />
            <div className="space-y-1">
              <div className="flex items-center justify-between gap-2">
                <label
                  htmlFor="airlock-sql-query"
                  className="flex items-center gap-1.5 text-xs font-medium text-slate-700"
                >
                  <Database className="h-3.5 w-3.5 text-slate-400" />
                  Optional DuckDB SQL query (validated by sqlglot AST gate)
                </label>
                {!selectedToolIsSql && (
                  <span className="font-mono text-[10px] text-slate-400">
                    SQL tool only
                  </span>
                )}
              </div>
              <input
                id="airlock-sql-query"
                type="text"
                value={sqlQuery}
                disabled={!selectedToolIsSql}
                onChange={(e) => updateDraft({ sqlQuery: e.target.value })}
                placeholder={
                  selectedToolIsSql
                    ? "e.g. SELECT * FROM wire_ledger LIMIT 10"
                    : "Select a SQL read tool to attach sql_query"
                }
                className="w-full rounded-md border border-slate-200 bg-slate-50/50 px-3 py-1.5 font-mono text-xs text-slate-900 placeholder:text-slate-400 disabled:bg-slate-100 disabled:text-slate-400 focus:border-blue-600 focus:bg-white focus:outline-none focus:ring-2 focus:ring-blue-600/15"
              />
            </div>
          </div>

          <div className="lg:col-span-6 space-y-2.5">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              <div>
                <label
                  htmlFor="airlock-tool-select"
                  className="block text-xs font-medium text-slate-700 mb-1"
                >
                  Proposed MCP tool
                </label>
                <select
                  id="airlock-tool-select"
                  value={toolName}
                  onChange={(e) => handleToolSelect(e.target.value)}
                  className="w-full rounded-md border border-slate-200 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/15"
                >
                  <option value="">Auto-resolve from scenario / LLM</option>
                  {(pack?.mcp_tools ?? []).map((t) => (
                    <option key={t.name} value={t.name}>
                      {t.name} ({t.kind})
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label
                  htmlFor="airlock-amount-field"
                  className="block text-xs font-medium text-slate-700 mb-1"
                >
                  Amount (<span className="font-mono text-slate-500">{monetaryKey}</span>)
                </label>
                <input
                  id="airlock-amount-field"
                  type="text"
                  value={amountInput}
                  onChange={(e) => handleAmountChange(e.target.value)}
                  placeholder="e.g. 12500.00"
                  className="w-full rounded-md border border-slate-200 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/15"
                />
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between mb-1">
                <label
                  htmlFor="airlock-args-json"
                  className="text-xs font-medium text-slate-700"
                >
                  Tool arguments (JSON)
                </label>
                {argsError && (
                  <span className="text-[11px] font-medium text-rose-600">
                    {argsError}
                  </span>
                )}
              </div>
              <textarea
                id="airlock-args-json"
                rows={3}
                value={argsJson}
                onChange={(e) => {
                  const nextText = e.target.value;
                  let patch: Partial<WorkbenchDraft> = { argsJson: nextText };
                  try {
                    const parsed = JSON.parse(nextText);
                    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
                      const obj = parsed as Record<string, unknown>;
                      const detected = detectMonetaryKey(obj);
                      const rawAmt = obj[detected];
                      patch = {
                        argsJson: nextText,
                        monetaryKey: detected,
                        amountInput:
                          rawAmt !== undefined && rawAmt !== null ? String(rawAmt) : "",
                      };
                    }
                  } catch {
                    // User mid-edit
                  }
                  updateDraft(patch);
                  setArgsError(null);
                }}
                className="w-full rounded-md border border-slate-200 bg-slate-50/50 px-3 py-1.5 font-mono text-xs text-slate-900 focus:border-blue-600 focus:bg-white focus:outline-none focus:ring-2 focus:ring-blue-600/15"
              />
            </div>

            <div>
              <div className="flex items-center justify-between mb-1">
                <label
                  htmlFor="airlock-idempotency-key"
                  className="text-xs font-medium text-slate-700"
                >
                  Idempotency key (auto-rotates after fresh run)
                </label>
                <button
                  type="button"
                  onClick={() => setIdempotencyKey(generateUuidV4())}
                  className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-600 hover:text-slate-900"
                >
                  <RefreshCw className="h-3 w-3" />
                  New UUID
                </button>
              </div>
              <input
                id="airlock-idempotency-key"
                type="text"
                value={idempotencyKey}
                onChange={(e) => setIdempotencyKey(e.target.value)}
                className="w-full rounded-md border border-slate-200 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-800 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/15"
              />
            </div>
          </div>
        </div>

        {/* Action Row */}
        <div className="mt-4 pt-3 border-t border-slate-100 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleRunFresh}
              disabled={isStreaming}
              className="inline-flex items-center gap-2 rounded-md bg-blue-700 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-800 disabled:opacity-50 transition-colors cursor-pointer"
            >
              <Play className="h-3.5 w-3.5" />
              {isStreaming ? "Streaming SSE Pipeline..." : "Run Through Airlock (SSE)"}
            </button>
            <button
              type="button"
              onClick={handleReplaySameKey}
              disabled={!canReplay409}
              title={
                canReplay409
                  ? `Re-send key ${lastSubmittedReq?.idempotency_key} to trigger HTTP 409 idempotency protection`
                  : "Run a STAGED 2PC write first to test 409 duplicate-key rejection"
              }
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50 disabled:opacity-45 transition-colors cursor-pointer"
            >
              <Repeat className="h-3.5 w-3.5 text-slate-500" />
              Replay Same Key (Test 409)
            </button>
          </div>
          {canReplay409 && lastSubmittedReq?.idempotency_key ? (
            <span className="font-mono text-[11px] text-slate-500">
              Staged key: {lastSubmittedReq.idempotency_key}
            </span>
          ) : (
            <span className="text-[11px] text-slate-500">
              Run a STAGED 2PC write first to test 409 duplicate-key rejection
            </span>
          )}
        </div>
      </section>

      {/* Error / 409 Conflict Banner */}
      <ErrorBanner
        error={error}
        context="session"
        onDismiss={() => setError(null)}
        titleOverride={
          error?.status === 409
            ? "409 Duplicate Idempotency Key — Replay blocked atomically"
            : undefined
        }
      />

      {/* Live SSE Pipeline Stage Progress */}
      {(isStreaming || stages.length > 0) && (
        <section className="rounded-md border border-slate-200 bg-white px-4 py-2.5">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-700 mr-1">
              <Terminal className="h-3.5 w-3.5 text-blue-700" />
              SSE Pipeline
            </span>
            {stages.map((st, idx) => {
              const isRunning = st.status === "running";
              return (
                <div key={`${st.stage}-${idx}`} className="inline-flex items-center gap-1.5">
                  {idx > 0 && <ArrowRight className="h-3 w-3 text-slate-300" />}
                  <span
                    className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-[11px] ${
                      isRunning
                        ? "border-blue-200 bg-blue-50 text-blue-800"
                        : "border-slate-200 bg-slate-50 text-slate-800"
                    }`}
                  >
                    {isRunning ? (
                      <span className="h-2 w-2 rounded-full bg-blue-600 animate-pulse" />
                    ) : (
                      <CheckCircle2 className="h-3 w-3 text-emerald-600" />
                    )}
                    <span>{st.label || st.stage}</span>
                    {st.detail && (
                      <span className="text-slate-500">({st.detail})</span>
                    )}
                  </span>
                </div>
              );
            })}
            {isStreaming && (
              <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-blue-700">
                <span className="h-1.5 w-1.5 rounded-full bg-blue-600 animate-pulse" />
                streaming...
              </span>
            )}
          </div>
        </section>
      )}

      {/* 3-Column Wire Proof Inspector */}
      <section className="grid grid-cols-1 xl:grid-cols-3 gap-4">
        {/* Column 1: Raw Client Input */}
        <div className="flex flex-col rounded-md border border-slate-200 bg-white">
          <div className="flex items-center justify-between gap-2 border-b border-slate-200 bg-slate-50/70 px-4 py-2.5">
            <div className="flex items-center gap-2">
              <span className="inline-flex h-5 w-5 items-center justify-center rounded border border-slate-300 bg-white font-mono text-[11px] font-semibold text-slate-700">
                1
              </span>
              <h3 className="text-xs font-semibold text-slate-900">
                Raw Client Input
              </h3>
            </div>
            {result ? (
              result.ingress.tainted || result.session_tainted ? (
                <StatusPill value="TAINTED_SOURCE" size="xs" />
              ) : (
                <span className="rounded border border-slate-200 bg-white px-1.5 py-0.5 font-mono text-[10px] text-slate-600">
                  TRUSTED
                </span>
              )
            ) : (
              <span className="font-mono text-[11px] text-slate-400">
                Pre-ingress
              </span>
            )}
          </div>

          <div className="p-4 flex-1 space-y-3">
            {!result ? (
              <p className="text-xs text-slate-500">
                Run a scenario to highlight detected ONNX NER and checksum-verified PII spans
                inside raw client input before tokenization.
              </p>
            ) : (
              <>
                <div className="rounded border border-slate-200 bg-slate-50/70 p-3 font-mono text-xs leading-relaxed text-slate-800 whitespace-pre-wrap break-words">
                  {rawSegments.length > 0
                    ? rawSegments.map((seg, i) => {
                        if (!seg.span) {
                          return <span key={i}>{seg.text}</span>;
                        }
                        const isNer = seg.span.detector.toLowerCase().includes("ner");
                        return (
                          <mark
                            key={i}
                            title={`${seg.span.entity_type} · ${seg.span.detector} -> ${seg.span.token}`}
                            className={`rounded px-1 py-0.5 border font-medium ${
                              isNer
                                ? "bg-indigo-50 text-indigo-900 border-indigo-200"
                                : "bg-sky-50 text-sky-900 border-sky-200"
                            }`}
                          >
                            {seg.text}
                            <sup className="ml-1 text-[9px] font-semibold opacity-75">
                              {seg.span.entity_type}
                            </sup>
                          </mark>
                        );
                      })
                    : submittedRawText || "(empty text)"}
                </div>

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-[11px] text-slate-500">
                    <span className="font-medium text-slate-700">
                      Detected PII / PHI spans ({result.ingress.spans.length})
                    </span>
                    <span className="font-mono">
                      detectors: {result.ingress.detectors_active.join(", ") || "regex"}
                    </span>
                  </div>
                  {result.ingress.spans.length === 0 ? (
                    <p className="rounded border border-dashed border-slate-200 px-2.5 py-2 text-xs text-slate-500">
                      No PII spans detected in raw input.
                    </p>
                  ) : (
                    <div className="divide-y divide-slate-100 rounded border border-slate-200 bg-white max-h-56 overflow-y-auto">
                      {result.ingress.spans.map((span, idx) => (
                        <div
                          key={`${span.token}-${idx}`}
                          className="flex items-center justify-between gap-2 px-2.5 py-1.5 text-xs"
                        >
                          <div className="shrink-0 flex items-center gap-1.5">
                            <span className="font-mono text-[11px] font-semibold text-slate-800 whitespace-nowrap">
                              {span.entity_type}
                            </span>
                            <DetectorBadge detector={span.detector} />
                            {span.source === "sql_query" && (
                              <span className="shrink-0 whitespace-nowrap rounded border border-amber-200 bg-amber-50 px-1 py-0.5 font-mono text-[9px] font-semibold text-amber-800">
                                SQL
                              </span>
                            )}
                            {span.suppressed && (
                              <span className="shrink-0 whitespace-nowrap rounded border border-rose-200 bg-rose-50 px-1 py-0.5 font-mono text-[9px] text-rose-700">
                                suppressed
                              </span>
                            )}
                          </div>
                          <span
                            title={span.token}
                            className="min-w-0 flex-1 text-right font-mono text-[11px] text-slate-600 truncate"
                          >
                            {span.token}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </>
            )}
          </div>
        </div>

        {/* Column 2: Outbound Masked Wire Payload */}
        <div className="flex flex-col rounded-md border border-slate-200 bg-white">
          <div className="flex items-center justify-between gap-2 border-b border-slate-200 bg-slate-50/70 px-4 py-2.5">
            <div className="flex items-center gap-2">
              <span className="inline-flex h-5 w-5 items-center justify-center rounded border border-slate-300 bg-white font-mono text-[11px] font-semibold text-slate-700">
                2
              </span>
              <h3 className="text-xs font-semibold text-slate-900">
                Outbound Masked Wire Payload
              </h3>
            </div>
            {result && (
              <ExecutionModeBadge
                mode={result.execution_mode}
                provider={result.proposed_action?.provider}
              />
            )}
          </div>

          <div className="p-4 flex-1 space-y-3">
            {!result ? (
              <p className="text-xs text-slate-500">
                Zero raw PII crosses the Airlock boundary. Every outbound wire payload is
                inspected here with 64-bit HMAC tokens and escaped literal smuggling proofs.
              </p>
            ) : (
              <>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center gap-1 rounded border border-emerald-200 bg-emerald-50 px-2 py-0.5 font-mono text-[11px] font-medium text-emerald-800">
                    <ShieldCheck className="h-3 w-3" />
                    raw_pii_present: false
                  </span>
                  {result.ingress.escaped_literal_tokens > 0 && (
                    <span className="inline-flex items-center gap-1 rounded border border-orange-200 bg-orange-50 px-2 py-0.5 font-mono text-[11px] font-medium text-orange-800">
                      <ShieldAlert className="h-3 w-3" />
                      {result.ingress.escaped_literal_tokens} smuggled token(s) escaped
                    </span>
                  )}
                </div>

                <div>
                  <div className="text-[11px] font-medium text-slate-700 mb-1">
                    Masked text transmitted upstream
                  </div>
                  <div className="rounded border border-slate-200 bg-slate-50/70 p-3 font-mono text-xs leading-relaxed text-slate-800 whitespace-pre-wrap break-words">
                    {maskedParts.map((part, idx) => {
                      if (part.kind === "plain") {
                        return <span key={idx}>{part.text}</span>;
                      }
                      if (part.kind === "escaped") {
                        return (
                          <span
                            key={idx}
                            className="inline-block rounded border border-orange-300 bg-orange-50 px-1 py-0.5 font-semibold text-orange-800"
                          >
                            {part.text}
                          </span>
                        );
                      }
                      const isNer = (part.detector || "").toLowerCase().includes("ner");
                      return (
                        <span
                          key={idx}
                          className={`inline-block rounded border px-1 py-0.5 font-semibold ${
                            isNer
                              ? "border-indigo-200 bg-indigo-50 text-indigo-800"
                              : "border-sky-200 bg-sky-50 text-sky-800"
                          }`}
                        >
                          {part.text}
                        </span>
                      );
                    })}
                  </div>
                </div>

                <div>
                  <div className="flex items-center justify-between text-[11px] mb-1">
                    <span className="font-medium text-slate-700">
                      Wire JSON envelope
                    </span>
                    <span className="font-mono text-slate-500">
                      confidence: {result.confidence_mode}
                    </span>
                  </div>
                  <pre className="rounded border border-slate-200 bg-slate-900 text-slate-100 p-3 font-mono text-[11px] leading-relaxed overflow-x-auto max-h-56">
                    {JSON.stringify(result.outbound_wire_payload, null, 2)}
                  </pre>
                </div>
              </>
            )}
          </div>
        </div>

        {/* Column 3: Egress Guard & Audit Result */}
        <div className="flex flex-col rounded-md border border-slate-200 bg-white">
          <div className="flex items-center justify-between gap-2 border-b border-slate-200 bg-slate-50/70 px-4 py-2.5">
            <div className="flex items-center gap-2">
              <span className="inline-flex h-5 w-5 items-center justify-center rounded border border-slate-300 bg-white font-mono text-[11px] font-semibold text-slate-700">
                3
              </span>
              <h3 className="text-xs font-semibold text-slate-900">
                Egress Guard & Audit Result
              </h3>
            </div>
            {result && <StatusPill value={result.egress.decision} />}
          </div>

          <div className="p-4 flex-1 space-y-3">
            {!result ? (
              <p className="text-xs text-slate-500">
                Displays Two-Layer Capability Taint verdicts, SQL AST results, 2PC Write Queue
                staging, W3C traceparent, and tamper-evident SHA-256 audit hash.
              </p>
            ) : (
              <>
                {/* Decision Metadata Grid */}
                <div className="rounded border border-slate-200 bg-slate-50/60 p-3 space-y-2 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-slate-500">Rule ID</span>
                    <span className="rounded border border-slate-200 bg-white px-1.5 py-0.5 font-mono text-[11px] font-semibold text-slate-900">
                      {result.egress.rule_id}
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-slate-500">Capability taint triggered</span>
                    {result.egress.taint_triggered ? (
                      <StatusPill value="TAINTED_SOURCE" size="xs" />
                    ) : (
                      <span className="font-mono text-[11px] text-slate-700">false</span>
                    )}
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-slate-500">Proposed tool</span>
                    <span className="font-mono text-[11px] font-medium text-slate-900">
                      {result.proposed_action.tool_name}
                    </span>
                  </div>
                  {result.egress.reason && (
                    <p className="pt-1.5 border-t border-slate-200 text-xs text-slate-700 leading-relaxed">
                      {result.egress.reason}
                    </p>
                  )}
                </div>

                {/* Evidence Spans */}
                {result.egress.evidence_spans &&
                  result.egress.evidence_spans.length > 0 && (
                    <div className="space-y-1">
                      <div className="text-[11px] font-medium text-slate-700">
                        Data-level evidence spans
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        {result.egress.evidence_spans.map((ev, idx) => (
                          <span
                            key={idx}
                            className="rounded border border-rose-200 bg-rose-50 px-2 py-0.5 font-mono text-[11px] text-rose-800"
                          >
                            {ev}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                {/* Staged 2PC Quick Link */}
                {stagedItem && (
                  <div className="rounded border border-amber-200 bg-amber-50/80 p-3 space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-amber-900">
                        Staged in 2PC Write Queue
                      </span>
                      <StatusPill value={stagedItem.status} size="xs" />
                    </div>
                    <div className="font-mono text-[11px] text-amber-900/90 break-all">
                      item: {stagedItem.id} · key: {stagedItem.idempotency_key}
                    </div>
                    <button
                      type="button"
                      onClick={onOpenApprovalQueue}
                      className="inline-flex items-center gap-1.5 rounded border border-amber-300 bg-white px-2.5 py-1 text-xs font-medium text-amber-900 hover:bg-amber-50 cursor-pointer"
                    >
                      <Shield className="h-3.5 w-3.5" />
                      Open Approval Queue
                      <ArrowRight className="h-3 w-3" />
                    </button>
                  </div>
                )}

                {/* DuckDB SQL Result Table */}
                {sqlTable && (
                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="font-medium text-slate-700">
                        DuckDB sandbox result ({sqlTable.rows.length} rows)
                      </span>
                      <span className="font-mono text-emerald-700">
                        external_access=false
                      </span>
                    </div>
                    <div className="overflow-x-auto rounded border border-slate-200 max-h-44">
                      <table className="min-w-full divide-y divide-slate-200 text-left font-mono text-[11px]">
                        <thead className="bg-slate-50 text-slate-600">
                          <tr>
                            {sqlTable.columns.map((col) => (
                              <th key={col} className="px-2 py-1.5 font-semibold">
                                {col}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 bg-white text-slate-800">
                          {sqlTable.rows.map((row, rIdx) => (
                            <tr key={rIdx}>
                              {row.map((cell, cIdx) => (
                                <td key={cIdx} className="px-2 py-1 whitespace-nowrap">
                                  {cell === null || cell === undefined
                                    ? "NULL"
                                    : String(cell)}
                                </td>
                              ))}
                            </tr>
                          ))}
                          {sqlTable.rows.length === 0 && (
                            <tr>
                              <td
                                colSpan={Math.max(1, sqlTable.columns.length)}
                                className="px-2 py-2 text-slate-500"
                              >
                                Query returned 0 rows.
                              </td>
                            </tr>
                          )}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

                {/* Cryptographic Audit Footer */}
                <div className="mt-auto pt-2 border-t border-slate-100 space-y-1.5 text-[11px]">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-slate-500 shrink-0">traceparent</span>
                    <span className="font-mono text-slate-700 truncate">
                      {result.traceparent}
                    </span>
                  </div>
                  {result.egress.audit_event?.event_hash && (
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-slate-500 shrink-0">SHA-256 hash</span>
                      <button
                        type="button"
                        onClick={copyEventHash}
                        className="inline-flex items-center gap-1 font-mono text-slate-800 hover:text-blue-700 truncate cursor-pointer"
                        title={result.egress.audit_event.event_hash}
                      >
                        <span className="truncate max-w-[200px]">
                          {result.egress.audit_event.event_hash}
                        </span>
                        {copiedHash ? (
                          <Check className="h-3 w-3 text-emerald-600 shrink-0" />
                        ) : (
                          <Copy className="h-3 w-3 text-slate-400 shrink-0" />
                        )}
                      </button>
                    </div>
                  )}
                </div>
              </>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
