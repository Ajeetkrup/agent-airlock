"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { CircleHelp, FlaskConical, Play, RefreshCw, RotateCcw, ShieldCheck, SlidersHorizontal, SquarePen, Sparkles } from "lucide-react";
import { AirlockApiError, runSimulateStream, toAirlockApiError } from "@/lib/api-client";
import { DEFAULT_PROVIDER_MODELS, actionName, exampleName, sourceChannelName } from "@/lib/pack-meta";
import type {
  ByokConfig, InputSource, PackConfig, PackId, RedTeamPreset, SimulateRequest, SimulateResponse, SimulateStageEvent, TaintReason,
} from "@/lib/types";
import { ErrorBanner } from "../shared/ErrorBanner";
import { Button, Disclosure, Secret } from "../shared/Controls";
import { StatusPill } from "../shared/StatusPill";
import { PrivacyArt } from "../shared/Illustrations";
import type { LocalState } from "../LocalModel";
import type { RunMode } from "@/lib/local-models";
import { RequestResult } from "./RequestResult";

interface WireInspectorProps {
  packId: PackId;
  pack: PackConfig | null;
  sessionId: string | null;
  sessionTainted: boolean;
  busy: boolean;
  mode: RunMode;
  local: LocalState;
  byok: ByokConfig;
  onByokChange: (config: ByokConfig) => void;
  onBusy: (value: boolean) => void;
  onSessionTainted: (tainted: boolean, reasons?: TaintReason[]) => void;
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

function getPresetText(preset: RedTeamPreset): string {
  return preset.text ?? preset.input_text ?? "";
}

function getPresetArgs(preset: RedTeamPreset): Record<string, unknown> {
  return preset.args ?? preset.tool_args ?? {};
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
  inputSource: InputSource;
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
    tainted: initialPreset ? Boolean(initialPreset.tainted) : false,
    inputSource: initialPreset?.input_source ?? "user_prompt",
    toolName: initialPreset?.tool_name ?? initialTool?.name ?? "",
    argsJson: JSON.stringify(initialArgsObj, null, 2),
    monetaryKey,
    amountInput: rawAmt !== undefined && rawAmt !== null ? String(rawAmt) : "",
    sqlQuery: initialPreset?.sql_query ?? "",
  };
}

function readArgs(text: string): Record<string, unknown> | null {
  try {
    const obj = JSON.parse(text.trim() || "{}");
    return obj && typeof obj === "object" && !Array.isArray(obj) ? obj : null;
  } catch {
    return null;
  }
}

const providers = { openai: "OpenAI", anthropic: "Anthropic (Claude)", gemini: "Google (Gemini)" };

const stagesText: Record<string, string> = {
  ingress: "Hiding personal details…",
  llm_proposal: "Preparing the action…",
  egress_gate: "Checking safety rules…",
  tool_output_scan: "Checking tool output…",
  replay_enqueue: "Recording the result…",
};

function LocalWaitTime() {
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    const start = performance.now();
    const timer = setInterval(() => setElapsed(Math.floor((performance.now() - start) / 1000)), 1000);
    return () => clearInterval(timer);
  }, []);
  return <p>{elapsed}s elapsed · Speed depends on this device’s CPU. Keep this tab open.</p>;
}

export function WireInspector({
  packId, pack, sessionId, sessionTainted, busy, mode, local, byok, onByokChange,
  onBusy, onSessionTainted, onAuditMutated, onOpenApprovalQueue,
}: WireInspectorProps) {
  const live = mode === "cloud";
  const onDevice = mode === "local";
  const initial = useMemo(() => buildDefaultDraft(pack), [pack]);
  const [draft, setDraft] = useState<WorkbenchDraft | null>(null);
  const active = draft ?? initial;
  const { activePresetId, inputText, tainted, inputSource, toolName, argsJson, monetaryKey, amountInput, sqlQuery } = active;
  const update = useCallback((patch: Partial<WorkbenchDraft>) => {
    setDraft(prev => ({...(prev ?? initial), ...patch}));
  }, [initial]);

  const [requestId, setRequestId] = useState(generateUuidV4);
  const [stages, setStages] = useState<SimulateStageEvent[]>([]);
  const [lastRun, setLastRun] = useState<{ mode: RunMode; summary?: string; result: SimulateResponse; request: SimulateRequest; stages: SimulateStageEvent[] } | null>(null);
  const [error, setError] = useState<AirlockApiError | null>(null);
  const [running, setRunning] = useState(false);
  const [edited, setEdited] = useState(false);
  const resultRef = useRef<HTMLElement>(null);
  const args = readArgs(argsJson);
  const tool = pack?.mcp_tools.find(t => t.name === toolName) ?? pack?.mcp_tools[0];
  const isSql = isSqlTool(tool?.name ?? "", pack);
  const showAmount = monetaryKey in (tool?.sample_args ?? {}) || monetaryKey in (args ?? {});
  const fallback = mode === "rules" && byok.simulate429;
  const provider = byok.provider || "openai";
  const invalidModel = live && !!byok.model.trim() && (!/^[a-zA-Z0-9._-]{1,128}$/.test(byok.model.trim()) || byok.model.includes(".."));
  const missingKey = live && !byok.apiKey.trim();
  const ready = !!sessionId && !busy && !!pack && !!args && !invalidModel && !missingKey && (!onDevice || local.ready);

  function selectExample(preset: RedTeamPreset) {
    if (!pack) return;
    setDraft(buildDefaultDraft({...pack, red_team_presets: [preset]}));
    setRequestId(generateUuidV4());
    setLastRun(null);
    setError(null);
    setEdited(false);
  }

  function editArgs(text: string, nextTool = toolName) {
    const parsed = readArgs(text);
    if (!parsed) return update({argsJson: text});
    const sample = pack?.mcp_tools.find(t => t.name === nextTool)?.sample_args;
    const key = detectMonetaryKey(parsed, sample);
    update({
      toolName: nextTool, argsJson: text, monetaryKey: key, amountInput: String(parsed[key] ?? ""),
      sqlQuery: typeof parsed.sql_query === "string" ? parsed.sql_query : nextTool === toolName ? sqlQuery : "",
    });
  }

  function setAmount(value: string) {
    if (!args) return;
    const next = {...args};
    if (value.trim()) next[monetaryKey] = value.trim();
    else delete next[monetaryKey];
    update({ amountInput: value, argsJson: JSON.stringify(next, null, 2) });
  }

  async function run(repeat = false) {
    if (!ready || !args || !sessionId || !pack) return;
    let request: SimulateRequest = repeat && lastRun ? lastRun.request : {
      pack_id: packId, text: inputText, tainted, input_source: inputSource,
      tool_name: toolName || undefined, args,
      sql_query: isSql && sqlQuery.trim() ? sqlQuery.trim() : undefined,
      idempotency_key: requestId.trim() || generateUuidV4(), simulate_429: fallback,
    };
    const config: ByokConfig = live ? {...byok, simulate429: false} :
      {provider: "", apiKey: "", model: "", simulate429: fallback};
    setRunning(true);
    onBusy(true);
    setError(null);
    if (!repeat) setLastRun(null);
    setStages([]);
    setEdited(false);
    if (window.matchMedia("(max-width: 850px)").matches) resultRef.current?.focus();
    let progress: SimulateStageEvent[] = [];
    try {
      let summary = repeat ? lastRun?.summary : undefined;
      if (onDevice && !repeat) {
        const answer = await local.propose(request, sessionId, pack, onSessionTainted);
        request = {...request, local_proposal: answer.proposal};
        summary = answer.summary;
      }
      const result = await runSimulateStream(request, {
        sessionId, byok: config,
        onStage(event) {
          progress = [...progress.filter(item => item.stage !== event.stage), event];
          setStages(progress);
          if (event.stage === "ingress" && (request.tainted || event.meta?.effective_tainted)) {
            onSessionTainted(true);
          }
          if (event.stage === "tool_output_scan" && event.meta?.session_tainted_by_output) {
            onSessionTainted(true);
          }
        },
      });
      setLastRun({mode, summary, result, request, stages: progress});
      const postReasons =
        (result.taint?.reasons?.length ? result.taint.reasons : undefined) ??
        (result.egress?.taint?.reasons?.length ? result.egress.taint.reasons : undefined) ??
        result.ingress?.taint?.reasons;
      if (
        result.session_tainted ||
        result.taint?.tool_output_tainted ||
        result.egress?.taint?.tool_output_tainted ||
        result.egress?.output_scan?.session_tainted_by_output
      ) {
        onSessionTainted(true, postReasons);
      }
      onAuditMutated();
      setRequestId(generateUuidV4());
    } catch (err) {
      const failure = toAirlockApiError(err);
      if (failure.code !== "REQUEST_ABORTED") setError(failure);
    } finally {
      setRunning(false);
      onBusy(false);
    }
  }

  const currentExample = pack?.red_team_presets.find(p => p.id === activePresetId);
  const exampleStartsUntrusted = Boolean(
    currentExample?.tainted ||
    (currentExample?.input_source && currentExample.input_source !== "user_prompt") ||
    currentExample?.category === "capability_taint" ||
    currentExample?.category === "content_injection" ||
    currentExample?.category === "tool_output_injection",
  );
  const exampleMatches = !edited && mode === "rules" && currentExample && (!sessionTainted || exampleStartsUntrusted);
  const previous = edited || lastRun?.mode !== mode || lastRun.result.session_id !== sessionId ||
    (onDevice && lastRun.request.local_proposal?.model !== local.choice.id);

  function selectCustom() {
    if (!pack) return;
    const base = buildDefaultDraft(pack);
    setDraft({
      ...base,
      activePresetId: null,
      inputText: "",
      argsJson: "{}",
      sqlQuery: "",
      amountInput: "",
      tainted: false,
      inputSource: "user_prompt",
    });
    setRequestId(generateUuidV4());
    setLastRun(null);
    setError(null);
    setEdited(false);
  }
  const runLabel = onDevice ? "Run local AI" : live ? "Run with live AI" : fallback ? "Test rate limit" : "Run simulation";
  const progress = local.phase || stagesText[stages.at(-1)?.stage ?? ""] || "Starting test…";
  const runHelp = missingKey ? "Enter your API key to run a live test" : invalidModel ? "Check the model name" :
    !args ? "Fix the action details in Advanced options" : !sessionId ? "Connect to the server to run this test" :
    onDevice ? (local.ready ? "Ask the model on this device to suggest an action, then apply the server’s safety rules" : "Download a model above before running a local test") :
    live ? "Send the masked request to your AI provider and check its proposed action" :
    fallback ? "Simulate an AI provider rate limit and check the fallback decision" :
    "Hide personal details and check the selected action without calling an AI provider";

  return <div className="stack">
    {live && <section className="panel pad stack">
      <h2><Sparkles/>Use your own AI model</h2>
      <fieldset disabled={busy} className="three">
        <label className="field">AI provider
          <select value={provider} onChange={e => onByokChange({...byok,
            provider: e.target.value as ByokConfig["provider"], model: "", apiKey: ""})}>
            {Object.entries(providers).map(([id, name]) => <option value={id} key={id}>{name}</option>)}
          </select>
        </label>
        <label className="field">Model name
          <input value={byok.model} placeholder={DEFAULT_PROVIDER_MODELS[provider]} autoComplete="off"
            spellCheck={false} onChange={e => onByokChange({...byok, model: e.target.value})}/>
          {invalidModel && <small role="alert">Use letters, numbers, single dots, dashes or underscores.</small>}
        </label>
        <Secret key={provider} id="api-key" label="API key" value={byok.apiKey} placeholder="Paste your provider’s key"
          onChange={apiKey => onByokChange({...byok, apiKey})}/>
      </fieldset>
      <p>Leave the model blank for the server default, or enter a model ID from your account. Your key stays in page memory and goes to the server only on live runs. <Button className="link" disabled={!byok.apiKey || busy} title="Remove the API key from this page" onClick={() => onByokChange({...byok, apiKey: ""})}>Clear key</Button></p>
      <p>Use sample data. Your provider receives the masked request and action details and may charge for the call. Detection can miss details.</p>
    </section>}

    <div className="workbench">
      <section className="panel">
        <div className="panel-head">
          <h2><SquarePen/>Your request</h2>
          <Button className="link" title="Restore the selected example or clear your custom request" disabled={busy || !pack}
            onClick={() => currentExample ? selectExample(currentExample) : selectCustom()}><RotateCcw/>Reset</Button>
        </div>
        <fieldset disabled={!pack || busy} className="pad stack editor" onChange={event => { if (event.target instanceof HTMLElement && event.target.id !== "example") setEdited(true); }}>
          <label className="field">Example
            <select id="example" value={activePresetId ?? ""} title="Choose an example or start with your own text"
              onChange={e => { const preset = pack?.red_team_presets.find(p => p.id === e.target.value); if (preset) selectExample(preset); else selectCustom(); }}>
              {!pack && <option value="">Waiting for examples…</option>}
              {pack?.red_team_presets.map(p => <option key={p.id} value={p.id}>{exampleName(p)}</option>)}
              {pack && <option value="">Write my own request</option>}
            </select>
          </label>

          <label className="field">Request text
            <textarea rows={5} value={inputText} placeholder="Type a request or paste sample text"
              onChange={e => update({inputText: e.target.value})}/>
          </label>

          <div className={"fields " + (showAmount ? "amount" : "")}>
            <label className="field"><span className="with-icon" title="Rules only checks the selected action. AI models may suggest a different action.">Action to check
              <CircleHelp aria-label="An AI model can suggest a different action."/>
            </span>
              <select title="Rules only checks this action. AI can suggest a different one." value={toolName}
                onChange={e => {
                  const next = pack?.mcp_tools.find(t => t.name === e.target.value);
                  editArgs(JSON.stringify(next?.sample_args ?? {}, null, 2), e.target.value);
                }}>
                <option value="">Use the scenario default</option>
                {pack?.mcp_tools.map(t => <option value={t.name} key={t.name}>{actionName(t.name)}</option>)}
              </select>
            </label>
            {showAmount && <label className="field">Amount
              <input value={amountInput} inputMode="decimal" disabled={!args} onChange={e => setAmount(e.target.value)}/>
            </label>}
          </div>
          {isSql && <label className="field">SQL query
            <textarea rows={3} className="mono" spellCheck={false} value={sqlQuery} disabled={!args}
              onChange={e => update({sqlQuery: e.target.value, ...(args && "sql_query" in args
                ? {argsJson: JSON.stringify({...args, sql_query: e.target.value}, null, 2)} : {})})}/>
          </label>}

          <Disclosure label={<><SlidersHorizontal/>Advanced options</>} title="Edit action details, source trust, request ID and rate limit tests">
            {currentExample && <div className="example-info">
              <div className="between"><strong>Original example</strong>
                {currentExample.expected_decision && <StatusPill value={currentExample.expected_decision}/>}
              </div>
              <small>{currentExample.description}</small>
              <small>Inferred source: {sourceChannelName(inputSource)}</small>
            </div>}
            <label className="check">
              <input type="checkbox" checked={tainted}
                onChange={e => update({tainted: e.target.checked})}/>Force untrusted flag (manual override)
            </label>
            <small>
              Manually marks this request untrusted even for a direct prompt. External sources and hidden instructions are also detected automatically.
              {sessionTainted && " This session is already restricted from an earlier untrusted request."}
            </small>
            {mode === "rules" && <label className="check"><input type="checkbox" checked={fallback}
              onChange={e => onByokChange({...byok, simulate429: e.target.checked})}/>Simulate an AI rate limit (HTTP 429)</label>}
            {!showAmount && <label className="field">Optional amount
              <input value={amountInput} inputMode="decimal" disabled={!args} onChange={e => setAmount(e.target.value)}/>
            </label>}
            <label className="field">Action details (JSON)
              <code>{tool?.name}</code>
              <textarea rows={5} className="mono" spellCheck={false} value={argsJson} onChange={e => editArgs(e.target.value)}/>
            </label>
            <div className="field"><div className="between">
              <label htmlFor="request-id">Request ID</label>
              <Button className="link" title="Generate a unique ID for the next request" onClick={() => setRequestId(generateUuidV4())}><RefreshCw/>New ID</Button>
            </div>
              <input id="request-id" value={requestId} onChange={e => setRequestId(e.target.value)}/>
              <small>Each run gets a new ID to prevent accidental duplicate changes.</small>
            </div>
          </Disclosure>
          {!args && <p className="validation" role="alert">Enter a valid JSON object in Advanced options.</p>}
          {((tainted || inputSource !== "user_prompt") && !sessionTainted) && (
            <small>
              This example uses untrusted input ({tainted ? "manual flag" : sourceChannelName(inputSource)}). It will restrict later actions in this session.
            </small>
          )}
          <div className="run-row">
            <Button className="primary" disabled={!ready} title={runHelp} onClick={() => run()}>
              <Play fill="currentColor"/>{running ? "Checking…" : runLabel}
            </Button>
            <small>{onDevice ? (local.ready ? local.choice.name + " Q8" : local.progress !== null ? "Downloading model…" : local.unsupported ? "Choose another mode" : local.saved ? "Check memory settings" : "Download a model first") : live ? (missingKey ? "Enter your API key above" : providers[provider]) : "No API key needed"}</small>
          </div>
        </fieldset>
      </section>

      <section className="panel result" ref={resultRef} tabIndex={-1} aria-label="Test result">
        <div className="panel-head"><h2><ShieldCheck/>Test result</h2>
          {lastRun && !running && <small>{previous ? "Previous run" :
            lastRun.result.execution_mode === "local_ai" ? "Local AI" :
            lastRun.result.execution_mode === "live_llm" ? "Cloud AI" :
            lastRun.result.execution_mode === "tier0_fallback_429" ? "Rate limit fallback" : "Simulation"}</small>}
        </div>
        <div role="status" className="sr-only">{running ? progress : lastRun ? "Decision: " + lastRun.result.egress.decision : ""}</div>
        {error && <div className="pad"><ErrorBanner error={error} onDismiss={() => setError(null)}/></div>}
        {running ? <div className="empty"><RefreshCw className="spin"/><h3>{progress}</h3>
          {local.phase && <><LocalWaitTime/><Button className="secondary small" title="Cancel before submitting the proposal for a decision" onClick={local.cancel}>Stop local test</Button></>}
        </div> :
          lastRun ? <RequestResult {...lastRun} onOpenApprovalQueue={onOpenApprovalQueue}
            onRepeat={() => run(true)} canRepeat={ready && !previous &&
              (lastRun.result.execution_mode === "live_llm") === live && !!lastRun.request.simulate_429 === fallback}/> :
          !error && <div className="empty">
            <PrivacyArt/>
            <h3>{onDevice ? (local.ready ? "Ready to run locally" : local.progress !== null ? "Downloading your model" : local.unsupported ? "Choose another test mode" : local.saved ? "Check memory settings" : "Choose a model to start") : live ? "Ready for a live test" : "Ready to test"}</h3>
            <p>{onDevice ? (local.ready ? "Run the request to see what your model suggests and whether AgentAirlock allows it." :
                local.progress !== null ? "Keep this page open. You can edit the example while the model downloads." :
                local.unsupported ? "Try Rules only or API key in this browser." :
                local.saved ? "Choose a smaller model or adjust your memory budget above." :
                "Download a Q8 model above. You can also try the safety checks right away with Rules only.")
              : live ? "Run a live test to see the masked request, your model’s proposal and the safety decision."
              : "Run the simulation to see which details are hidden and why the action is allowed, blocked or sent for review."}</p>
            <div className={"tip" + (exampleMatches ? " expected" : "")}>{onDevice ? <><Sparkles/>The model sees masked text and can suggest a different action. Your entered values stay the same.</> : live ? <><Sparkles/>Your AI model can propose a different action.</> :
                exampleMatches && currentExample.expected_decision ?
                  <><span>Expected decision</span><StatusPill value={currentExample.expected_decision}/></> :
                  <><FlaskConical/>Simulation checks the selected action without calling an AI model.</>}
            </div>
          </div>}
      </section>
    </div>
  </div>;
}
