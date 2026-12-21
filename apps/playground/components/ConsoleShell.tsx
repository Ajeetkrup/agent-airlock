"use client";

import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import {
  Check, CircleHelp, ClipboardCheck, Cpu, FileSearch, FlaskConical, History,
  MessagesSquare, RefreshCw, Settings2, ShieldAlert, SlidersHorizontal, Sparkles, X,
} from "lucide-react";
import {
  AirlockApiError, BACKEND_BASE_URL, fetchPackConfig, fetchReadyStatus, mintSession, toAirlockApiError,
} from "@/lib/api-client";
import { buildMcpClientConfigSnippet, isValidPackId, PACK_META, PACK_ORDER, taintOriginLabel } from "@/lib/pack-meta";
import type { ByokConfig, PackConfig, PackId, ReadyStatus, SessionResponse, TaintReason, WorkspaceTab } from "@/lib/types";
import { Button, CopyButton, Disclosure } from "./shared/Controls";
import { Brand, ScenarioArt } from "./shared/Illustrations";
import { ErrorBanner } from "./shared/ErrorBanner";
import { LocalModelPanel, useLocalModel } from "./LocalModel";
import type { RunMode } from "@/lib/local-models";
import { WireInspector } from "./wire-inspector/WireInspector";
import { PdfRedactor } from "./pdf-redactor/PdfRedactor";
import { ApprovalQueue } from "./approval-queue/ApprovalQueue";
import { PolicyReplay } from "./policy-replay/PolicyReplay";

const views = {
  wire: {
    label: "Test a request", icon: MessagesSquare, title: "Test an AI request",
    help: "See what personal information AgentAirlock hides and whether it allows the action.",
  },
  pdf: {
    label: "Check a PDF", icon: FileSearch, title: "Hide private details in a PDF",
    help: "Upload a text PDF or try a sample to see what gets covered. Your original file stays unchanged.",
  },
  queue: {
    label: "Review activity", icon: History, title: "Review requests and decisions",
    help: "Approve or reject pending changes, see past decisions and check that the history is intact.",
  },
  replay: {
    label: "Test rules", icon: SlidersHorizontal, title: "Test changes to safety rules",
    help: "Compare decisions on 20 saved examples. Your test won’t change the active rules.",
  },
};

const tabs = Object.keys(views) as WorkspaceTab[];

export function ConsoleShell() {
  const router = useRouter();
  const param = useSearchParams().get("pack");
  const packId: PackId = isValidPackId(param) ? param : "fintech";
  const [tab, setTab] = useState<WorkspaceTab>("wire");
  const [dialog, setDialog] = useState<"help" | "settings" | null>(null);
  const modal = useRef<HTMLDialogElement>(null);
  const [attempt, setAttempt] = useState(0);
  const [ready, setReady] = useState<ReadyStatus | null>(null);
  const [pack, setPack] = useState<PackConfig | null>(null);
  const [session, setSession] = useState<SessionResponse | null>(null);
  const [tainted, setTainted] = useState(false);
  const [sessionTaintReasons, setSessionTaintReasons] = useState<TaintReason[]>([]);
  const [busy, setBusy] = useState(false);
  const [rotating, setRotating] = useState(false);
  const [connectionError, setConnectionError] = useState<AirlockApiError | null>(null);
  const [sessionError, setSessionError] = useState<AirlockApiError | null>(null);
  const [history, setHistory] = useState(false);
  const [refresh, setRefresh] = useState(0);

  // Credentials stay in component state only. The API client receives the active mode only.
  const [mode, setMode] = useState<RunMode>("local");
  const local = useLocalModel();
  const [byok, setByok] = useState<ByokConfig>({ provider: "openai", model: "", apiKey: "", simulate429: false });
  const [reviewerToken, setReviewerToken] = useState("");
  const [reviewerId, setReviewerId] = useState("reviewer@airlock.local");

  useEffect(() => {
    const controller = new AbortController();
    const {signal} = controller;
    Promise.all([fetchReadyStatus(signal), fetchPackConfig(packId, signal), mintSession()])
      .then(([status, config, minted]) => {
        if (signal.aborted) return;
        setPack(config);
        setReady(status);
        setSession(minted);
        setTainted(false);
        setSessionTaintReasons([]);
        setConnectionError(null);
        setSessionError(null);
      }).catch(err => {
        if (!signal.aborted) setConnectionError(toAirlockApiError(err));
      });
    return () => controller.abort();
  }, [packId, attempt]);

  const origin = useSyncExternalStore(
    () => () => {},
    () => window.location.origin,
    () => "",
  );

  useEffect(() => {
    if (dialog) modal.current?.showModal();
    else modal.current?.close();
  }, [dialog]);

  const current = pack?.pack_id === packId ? pack : null;
  const connected = !!current && !!session && !connectionError;
  const serverUrl = BACKEND_BASE_URL || origin;
  const endpoint = serverUrl + (current?.mcp_endpoint_path || "/mcp/" + packId);
  const snippet = buildMcpClientConfigSnippet(serverUrl || "https://your-space.hf.space", packId);
  const error = connectionError ?? sessionError;

  function changePack(next: PackId) {
    if (packId === next) return;
    setSession(null);
    setTainted(false);
    setSessionTaintReasons([]);
    setConnectionError(null);
    setSessionError(null);
    router.replace("/?pack=" + next, {scroll: false});
  }

  async function newSession() {
    setRotating(true);
    try {
      setSession(await mintSession());
      setSessionError(null);
      setTainted(false);
      setSessionTaintReasons([]);
      setDialog(null);
    } catch (err) {
      setSessionError(toAirlockApiError(err));
    } finally {
      setRotating(false);
    }
  }

  async function checkServer() {
    if (!connected) {
      setConnectionError(null);
      setAttempt(n => n + 1);
      return;
    }
    try {
      setReady(await fetchReadyStatus());
    } catch (err) {
      setConnectionError(toAirlockApiError(err));
    }
  }

  function navigate(next: WorkspaceTab) {
    setTab(next);
    if (next === "queue") setRefresh(n => n + 1);
    window.scrollTo(0, 0);
  }

  const recordSessionTaint = (value: boolean, reasons?: TaintReason[]) => {
    if (!value) return;
    setTainted(true);
    if (!reasons?.length) return;
    const ownReasons = reasons.filter(r => r.origin !== "session_inherited");
    if (!ownReasons.length) return;
    setSessionTaintReasons(prev => {
      const next = [...prev];
      for (const reason of ownReasons) {
        if (!next.some(item => item.origin === reason.origin && item.code === reason.code)) {
          next.push(reason);
        }
      }
      return next.slice(-6);
    });
  };

  const sessionTaintSummary = (() => {
    if (!sessionTaintReasons.length) return "";
    const labels: string[] = [];
    for (const r of sessionTaintReasons) {
      const lbl = r.origin === "source_channel" ? r.label : taintOriginLabel(r.origin);
      if (lbl && !labels.includes(lbl)) labels.push(lbl);
    }
    return labels.join(", ");
  })();

  const common = {
    packId, pack: current, sessionId: connected && !rotating ? session.session_id : null,
    onSessionTainted: recordSessionTaint,
    onAuditMutated: () => setRefresh(n => n + 1),
    onBusy: setBusy, busy: busy || rotating,
  };

  return <>
    <header className="top">
      <div className="bar">
        <Brand/>
        <nav aria-label="Playground tools">
          {tabs.map(id => {
            const {icon: Icon, label, help} = views[id];
            return <Button key={id} title={help} aria-current={tab === id ? "page" : undefined}
              onClick={() => navigate(id)}><Icon/>{label}</Button>;
          })}
        </nav>
        <div className="utilities">
          <Button className="connection" title="Check the connection to the AgentAirlock server" disabled={busy || rotating} onClick={checkServer}>
            <i className={connectionError ? "offline" : connected && ready?.status === "ready" ? "online" : ""}/>
            {connectionError ? "Offline" : connected ? (ready?.status === "ready" ? "Connected" : "Not ready") : "Connecting…"}
          </Button>
          <Button className="icon" aria-label="How it works" title="Learn how to run a test and read a decision" onClick={() => setDialog("help")}><CircleHelp/></Button>
          <Button className="icon" aria-label="Settings" title="View server details, start a new session or connect an MCP client" onClick={() => setDialog("settings")}><Settings2/></Button>
        </div>
      </div>
    </header>

    <main>
      <div className="intro">
        <div><h1>{views[tab].title}</h1><p>{views[tab].help}</p></div>
        {tab === "wire" && <div className="segments modes" role="group" aria-label="How to run the test">
          <Button aria-pressed={mode === "local"} disabled={busy} title="Download and run a Q8 model in your browser without an API key"
            onClick={() => setMode("local")}><Cpu/>Local AI</Button>
          <Button aria-pressed={mode === "cloud"} disabled={busy} title="Choose OpenAI, Claude or Gemini and enter your own API key"
            onClick={() => setMode("cloud")}><Sparkles/>API key</Button>
          <Button aria-pressed={mode === "rules"} disabled={busy} title="Simulate a request using only the safety rules, without a model or download"
            onClick={() => setMode("rules")}><FlaskConical/>Rules only</Button>
        </div>}
        {tab !== "wire" && <label className="scope">Scenario
          <select value={packId} disabled={busy || rotating} onChange={e => changePack(e.target.value as PackId)}>
            {PACK_ORDER.map(id => <option key={id} value={id}>{PACK_META[id].label}</option>)}
          </select>
        </label>}
      </div>

      {error && <div className="notice bad" role="alert">
        <ShieldAlert/><div className="grow">
          <strong>{connectionError ? "Can’t connect to the playground" : "Couldn’t start a new session"}</strong>
          <p>Check that the server at <code>{serverUrl || "this server"}</code> is running and allows this site.</p>
          <Disclosure label="Connection details" title="Show the connection error"><p>{error.message}</p></Disclosure>
        </div>
        <Button className="secondary" title="Reconnect and start a new session" onClick={() => void (connectionError ? checkServer() : newSession())}>Try again</Button>
      </div>}

      {tab === "wire" && <div className="scenarios" role="group" aria-label="Choose a scenario">
        {PACK_ORDER.map(id => <Button key={id} aria-pressed={id === packId}
          disabled={busy || rotating} onClick={() => changePack(id)}
          title={PACK_META[id].help + (id !== packId ? " Switching scenarios starts a new session." : "")}>
          <ScenarioArt id={id}/><span><strong>{PACK_META[id].label}</strong><small>{PACK_META[id].tagline}</small></span>
          {packId === id && <Check className="selected"/>}
        </Button>)}
      </div>}

      {tainted && (tab === "wire" || tab === "pdf") && <div className="notice wait">
        <ShieldAlert/><div className="grow"><strong>This session includes untrusted content.</strong>
          <p>{sessionTaintSummary
            ? `This session became restricted after: ${sessionTaintSummary}. Risky actions stay restricted until you start a new session.`
            : "Risky actions stay restricted until you start a new session."}</p>
        </div>
        <Button className="secondary small" disabled={busy || rotating} title="Start a fresh session to test trusted content again" onClick={newSession}>
          <RefreshCw/>New session
        </Button>
      </div>}

      <div hidden={tab !== "wire"}>
        {mode === "local" && <LocalModelPanel local={local} busy={busy}/>}
        <WireInspector key={packId} {...common} sessionTainted={tainted}
          mode={mode} local={local} byok={byok} onByokChange={setByok} onOpenApprovalQueue={() => {setHistory(false); navigate("queue");}}/>
      </div>
      <div hidden={tab !== "pdf"}>
        <PdfRedactor key={packId} {...common}/>
      </div>
      <div hidden={tab !== "queue"}>
        <ApprovalQueue key={packId} {...common} refreshSignal={refresh} history={history} onHistoryChange={setHistory}
          reviewerToken={reviewerToken} onReviewerTokenChange={setReviewerToken}
          reviewerId={reviewerId} onReviewerIdChange={setReviewerId}/>
      </div>
      <div hidden={tab !== "replay"}>
        <PolicyReplay key={packId} {...common}/>
      </div>
    </main>

    <dialog ref={modal} onCancel={() => setDialog(null)} aria-labelledby="dialog-heading">
      <div className="panel-head">
        <h2 id="dialog-heading">{dialog === "help" ? "How AgentAirlock works" : "Settings"}</h2>
        <Button className="icon" title="Close this window" aria-label="Close" onClick={() => setDialog(null)}><X/></Button>
      </div>
      {dialog === "help" ? <div className="pad stack guide">
        <p>AgentAirlock checks what an AI can see and do. Try the sample request first. No account or API key is needed.</p>
        <h3><Cpu/>Local AI</h3>
        <p>Choose an 8-bit model and download it once. The server hides detected personal details, then the model on this device suggests an action. The server applies the rules to that action and your original values. You still need a connection to AgentAirlock.</p>
        <h3><FlaskConical/>Rules only</h3>
        <p>Choose an example and run it. The server hides detected personal details, then checks the selected action and its values against the rules. Editing the text alone won’t change the selected action.</p>
        <h3><Sparkles/>API key</h3>
        <p>Your provider receives the masked request and action details and can propose a different action. The same rules check its proposal. Use sample data because detection can miss details. Provider charges may apply.</p>
        <h3><ClipboardCheck/>Read the decision</h3>
        <p>Allowed means the action passed the check. Blocked means a rule stopped it. Needs review means someone with reviewer access must decide. Tests can create review items and history entries, but won’t move real money.</p>
        <p>Use Check a PDF to preview hidden details without calling a model. Test rules lets you try a change without applying it.</p>
      </div> : <div className="pad stack">
        <h3>Server and session</h3>
        <code>{serverUrl || "this server"}</code>
        <p>Database: {ready?.dialect || "Unavailable"}<br/>Name detection: {ready?.onnx_ner ? (ready.onnx_ner_model ? `${ready.onnx_ner} (${ready.onnx_ner_model})` : ready.onnx_ner) : "Unavailable"}<br/>Injection detector: {ready?.onnx_injection ? (ready.onnx_injection_model ? `${ready.onnx_injection} (${ready.onnx_injection_model})` : ready.onnx_injection) : "Unavailable"}</p>
        {session && <><p>Session ID · {session.ttl_seconds} seconds</p><code>{session.session_id}</code></>}
        <div className="row">
          <Button className="secondary" disabled={busy || rotating} title="Check whether the server is available" onClick={checkServer}>Check connection</Button>
          <Button className="secondary" disabled={!connected || busy || rotating} title="Reset the session’s trust state and get a new session ID" onClick={newSession}>New session</Button>
        </div>
        <ErrorBanner error={error}/>
        <h3>Connect another app</h3>
        <p>Use this MCP address for {PACK_META[packId].label} in a compatible client such as Cursor or Claude Desktop.</p>
        <code>{endpoint}</code><div className="row"><CopyButton value={endpoint} label="address"/><CopyButton value={snippet} label="JSON"/></div>
        <Disclosure label="Client configuration" title="Show the JSON settings for your MCP client"><pre>{snippet}</pre></Disclosure>
      </div>}
    </dialog>
  </>;
}
