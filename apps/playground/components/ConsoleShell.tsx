"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import {
  Activity,
  Check,
  ChevronDown,
  ChevronUp,
  ClipboardList,
  Code2,
  Copy,
  Eye,
  EyeOff,
  FileSearch,
  GitCompare,
  KeyRound,
  RefreshCw,
  Shield,
  Sliders,
  Terminal,
} from "lucide-react";
import {
  AirlockApiError,
  BACKEND_BASE_URL,
  fetchPackConfig,
  fetchReadyStatus,
  mintSession,
  toAirlockApiError,
} from "@/lib/api-client";
import {
  buildMcpClientConfigSnippet,
  DEFAULT_PROVIDER_MODELS,
  isValidPackId,
  PACK_META,
  PACK_ORDER,
} from "@/lib/pack-meta";
import type {
  ByokConfig,
  ExecutionMode,
  LlmProvider,
  PackConfig,
  PackId,
  ReadyStatus,
  WorkspaceTab,
} from "@/lib/types";
import { ErrorBanner } from "@/components/shared/ErrorBanner";
import { ExecutionModeBadge } from "@/components/shared/StatusPill";
import { WireInspector } from "@/components/wire-inspector/WireInspector";
import { PdfRedactor } from "@/components/pdf-redactor/PdfRedactor";
import { ApprovalQueue } from "@/components/approval-queue/ApprovalQueue";
import { PolicyReplay } from "@/components/policy-replay/PolicyReplay";

function truncateSession(sessionId: string | null): string {
  if (!sessionId) return "unminted";
  if (sessionId.length <= 14) return sessionId;
  return `${sessionId.slice(0, 8)}…${sessionId.slice(-4)}`;
}

function formatDialectLabel(dialect: string | undefined): string {
  if (!dialect) return "Unknown DB";
  const norm = dialect.toLowerCase();
  if (norm.includes("sqlite")) return "SQLite WAL";
  if (norm.includes("postgres")) return "Postgres";
  return dialect;
}

function formatOnnxLabel(status: string | undefined): string {
  if (!status) return "Unknown";
  const norm = status.toLowerCase();
  if (norm === "loaded" || norm === "ready") return "Loaded";
  if (norm === "disabled") return "Disabled";
  return status;
}

export function ConsoleShell() {
  const router = useRouter();
  const searchParams = useSearchParams();

  const urlPackParam = searchParams.get("pack");
  const packId: PackId = isValidPackId(urlPackParam) ? urlPackParam : "fintech";

  const [activeTab, setActiveTab] = useState<WorkspaceTab>("wire");

  // Strictly React memory state (NEVER localStorage or sessionStorage!)
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [sessionTtl, setSessionTtl] = useState<number | null>(null);
  const [sessionTainted, setSessionTainted] = useState<boolean>(false);
  const [isMintingSession, setIsMintingSession] = useState<boolean>(false);
  const [reviewerToken, setReviewerToken] = useState<string>("");
  const [reviewerId, setReviewerId] = useState<string>("reviewer@airlock.local");
  const sessionReqSeqRef = useRef<number>(0);

  const [byok, setByok] = useState<ByokConfig>({
    provider: "",
    model: "",
    apiKey: "",
    simulate429: false,
  });
  const [showByokDrawer, setShowByokDrawer] = useState<boolean>(false);
  const [showApiKey, setShowApiKey] = useState<boolean>(false);
  const [showMcpSnippet, setShowMcpSnippet] = useState<boolean>(false);
  const [copiedEndpoint, setCopiedEndpoint] = useState<boolean>(false);
  const [copiedSnippet, setCopiedSnippet] = useState<boolean>(false);

  const [readyStatus, setReadyStatus] = useState<ReadyStatus | null>(null);
  const [readyError, setReadyError] = useState<AirlockApiError | null>(null);
  const [packConfig, setPackConfig] = useState<PackConfig | null>(null);
  const [packError, setPackError] = useState<AirlockApiError | null>(null);
  const [lastExecutionMode, setLastExecutionMode] = useState<ExecutionMode | null>(null);
  const [auditRefreshSignal, setAuditRefreshSignal] = useState<number>(0);

  const derivedExecutionMode: ExecutionMode = useMemo(() => {
    if (byok.simulate429) return "tier0_fallback_429";
    if (lastExecutionMode) return lastExecutionMode;
    if (byok.provider && byok.apiKey.trim()) return "live_llm";
    return "deterministic_simulation";
  }, [byok.simulate429, byok.provider, byok.apiKey, lastExecutionMode]);

  const mcpEndpointUrl = useMemo(() => {
    const path = packConfig?.mcp_endpoint_path || `/mcp/${packId}`;
    return `${BACKEND_BASE_URL}${path.startsWith("/") ? path : `/${path}`}`;
  }, [packConfig, packId]);

  const mcpSnippetJson = useMemo(
    () => buildMcpClientConfigSnippet(BACKEND_BASE_URL, packId),
    [packId],
  );

  const refreshReady = useCallback(async () => {
    try {
      const status = await fetchReadyStatus();
      setReadyStatus(status);
      setReadyError(null);
    } catch (err) {
      setReadyStatus(null);
      setReadyError(toAirlockApiError(err));
    }
  }, []);

  const rotateSession = useCallback(async () => {
    const reqSeq = ++sessionReqSeqRef.current;
    setIsMintingSession(true);
    try {
      const minted = await mintSession();
      if (sessionReqSeqRef.current === reqSeq) {
        setSessionId(minted.session_id);
        setSessionTtl(minted.ttl_seconds);
        setSessionTainted(false);
      }
    } catch (err) {
      if (sessionReqSeqRef.current === reqSeq) {
        setReadyError(toAirlockApiError(err));
      }
    } finally {
      if (sessionReqSeqRef.current === reqSeq) {
        setIsMintingSession(false);
      }
    }
  }, []);

  // Mint ephemeral vault session & check backend readiness in parallel on mount
  useEffect(() => {
    let active = true;
    const reqSeq = ++sessionReqSeqRef.current;

    const readyTask = fetchReadyStatus()
      .then((status) => {
        if (active) {
          setReadyStatus(status);
          setReadyError(null);
        }
      })
      .catch((err) => {
        if (active) {
          setReadyStatus(null);
          setReadyError(toAirlockApiError(err));
        }
      });

    const sessionTask = mintSession()
      .then((minted) => {
        if (active && sessionReqSeqRef.current === reqSeq) {
          setSessionId(minted.session_id);
          setSessionTtl(minted.ttl_seconds);
          setSessionTainted(false);
        }
      })
      .catch((err) => {
        if (active && sessionReqSeqRef.current === reqSeq) {
          setReadyError(toAirlockApiError(err));
        }
      });

    void Promise.all([readyTask, sessionTask]);
    return () => {
      active = false;
    };
  }, []);

  // Fetch active pack config whenever ?pack= changes
  useEffect(() => {
    const controller = new AbortController();

    fetchPackConfig(packId, controller.signal)
      .then((cfg) => {
        setPackConfig(cfg);
        setPackError(null);
      })
      .catch((err) => {
        const apiErr = toAirlockApiError(err);
        if (apiErr.code !== "REQUEST_ABORTED") {
          setPackConfig(null);
          setPackError(apiErr);
        }
      });

    return () => controller.abort();
  }, [packId]);

  const handleSelectPack = (nextPack: PackId) => {
    if (nextPack === packId) return;
    setPackError(null);
    setSessionTainted(false);
    void rotateSession();
    router.replace(`/?pack=${nextPack}`, { scroll: false });
  };

  const selectTab = useCallback((nextTab: WorkspaceTab) => {
    setActiveTab(nextTab);
    if (nextTab === "queue") {
      setAuditRefreshSignal((n) => n + 1);
    }
  }, []);

  const handleProviderChange = (provider: LlmProvider) => {
    setLastExecutionMode(null);
    if (provider === "") {
      setByok((prev) => ({
        ...prev,
        provider: "",
        model: "",
        apiKey: "",
      }));
      return;
    }
    setByok((prev) => ({
      ...prev,
      provider,
      model: DEFAULT_PROVIDER_MODELS[provider] ?? "",
    }));
  };

  const handleCopy = async (text: string, which: "endpoint" | "snippet") => {
    try {
      await navigator.clipboard.writeText(text);
      if (which === "endpoint") {
        setCopiedEndpoint(true);
        setTimeout(() => setCopiedEndpoint(false), 1800);
      } else {
        setCopiedSnippet(true);
        setTimeout(() => setCopiedSnippet(false), 1800);
      }
    } catch {
      // Clipboard unavailable
    }
  };

  const activePackMeta = PACK_META[packId];

  const tabs: { id: WorkspaceTab; label: string; icon: typeof Terminal }[] = [
    { id: "wire", label: "Wire Proof Inspector", icon: Terminal },
    { id: "pdf", label: "PDF Redactor", icon: FileSearch },
    { id: "queue", label: "Approval Queue & Audit", icon: ClipboardList },
    { id: "replay", label: "Policy Replay", icon: GitCompare },
  ];

  return (
    <div className="min-h-screen flex flex-col bg-[#F8FAFC] text-[#0F172A]">
      {/* Primary Top Console Header */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white">
        <div className="mx-auto max-w-[1440px] px-4 sm:px-5">
          <div className="min-h-14 py-2 flex flex-wrap items-center justify-between gap-3">
            {/* Brand + Pack Switcher */}
            <div className="flex flex-wrap items-center gap-3">
              <div className="flex items-center gap-2 pr-3 border-r border-slate-200">
                <span className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-slate-200 bg-slate-900 text-white">
                  <Shield className="h-4 w-4" strokeWidth={1.75} />
                </span>
                <div className="leading-tight">
                  <div className="text-sm font-semibold tracking-tight text-slate-900">
                    AgentAirlock
                  </div>
                  <div className="font-mono text-[10px] text-slate-500">
                    MCP Security Gateway
                  </div>
                </div>
              </div>

              {/* Domain Pack Switcher (?pack=clinical|fintech|sql|ops) */}
              <nav aria-label="Domain packs" className="inline-flex items-center rounded-md border border-slate-200 bg-slate-50 p-0.5">
                {PACK_ORDER.map((id) => {
                  const selected = id === packId;
                  return (
                    <button
                      key={id}
                      type="button"
                      onClick={() => handleSelectPack(id)}
                      className={`rounded px-2.5 py-1 text-xs font-medium transition-colors cursor-pointer ${
                        selected
                          ? "bg-white text-slate-900 shadow-2xs ring-1 ring-slate-200"
                          : "text-slate-600 hover:text-slate-900"
                      }`}
                    >
                      {PACK_META[id].label}
                    </button>
                  );
                })}
              </nav>
            </div>

            {/* Live Ready Indicator + Session + Execution Mode + BYOK Trigger */}
            <div className="flex flex-wrap items-center gap-2">
              {/* Backend /ready Status Indicator */}
              <button
                type="button"
                onClick={() => void refreshReady()}
                title="Refresh GET /ready backend status"
                className={`inline-flex items-center gap-1.5 rounded border px-2 py-1 text-xs font-mono transition-colors cursor-pointer ${
                  readyStatus?.status === "ready"
                    ? "border-emerald-200 bg-emerald-50/70 text-emerald-800 hover:bg-emerald-50"
                    : "border-rose-200 bg-rose-50 text-rose-800 hover:bg-rose-100/70"
                }`}
              >
                <Activity className="h-3.5 w-3.5 shrink-0" />
                {readyStatus?.status === "ready" ? (
                  <span>
                    {formatDialectLabel(readyStatus.dialect)} · ONNX NER:{" "}
                    {formatOnnxLabel(readyStatus.onnx_ner)}
                  </span>
                ) : (
                  <span>Backend Offline</span>
                )}
              </button>

              {/* Ephemeral Session Badge (RAM only) */}
              <div className="inline-flex items-center rounded border border-slate-200 bg-slate-50 text-xs">
                <span
                  className="px-2 py-1 font-mono text-[11px] text-slate-700"
                  title={
                    sessionId
                      ? `In-memory X-Airlock-Session (TTL ${sessionTtl ?? 900}s): ${sessionId}`
                      : "No active vault session"
                  }
                >
                  sess: {truncateSession(sessionId)}
                </span>
                <button
                  type="button"
                  onClick={() => void rotateSession()}
                  disabled={isMintingSession}
                  className="inline-flex items-center gap-1 border-l border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50 cursor-pointer rounded-r"
                >
                  <RefreshCw
                    className={`h-3 w-3 ${isMintingSession ? "animate-spin" : ""}`}
                  />
                  Rotate Session
                </button>
              </div>

              {/* Sticky Session Taint Alert Badge */}
              {sessionTainted && (
                <button
                  type="button"
                  onClick={() => void rotateSession()}
                  disabled={isMintingSession}
                  title="Sticky session taint is active on the current vault session. Click to mint a fresh untainted session."
                  className="inline-flex items-center gap-1.5 rounded border border-purple-300 bg-purple-50 px-2.5 py-1 text-xs font-semibold text-purple-900 hover:bg-purple-100 disabled:opacity-50 transition-colors cursor-pointer"
                >
                  <span className="h-1.5 w-1.5 rounded-full bg-rose-600 shrink-0" />
                  <span>Session Tainted — Rotate to Clear</span>
                </button>
              )}

              {/* Execution Mode Badge */}
              <ExecutionModeBadge
                mode={derivedExecutionMode}
                provider={byok.provider || undefined}
              />

              {/* BYOK Drawer Toggle */}
              <button
                type="button"
                onClick={() => setShowByokDrawer((v) => !v)}
                className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors cursor-pointer ${
                  showByokDrawer || byok.apiKey || byok.simulate429
                    ? "border-blue-300 bg-blue-50 text-blue-800"
                    : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
                }`}
              >
                <Sliders className="h-3.5 w-3.5" />
                BYOK & Mode
                {showByokDrawer ? (
                  <ChevronUp className="h-3.5 w-3.5" />
                ) : (
                  <ChevronDown className="h-3.5 w-3.5" />
                )}
              </button>
            </div>
          </div>
        </div>

        {/* MCP Endpoint Bar & Context Strip */}
        <div className="border-t border-slate-200 bg-slate-50/75">
          <div className="mx-auto max-w-[1440px] px-4 sm:px-5 py-2 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex flex-wrap items-center gap-2 min-w-0">
              <span className="font-semibold text-slate-800">
                {packConfig?.name || activePackMeta.label}
              </span>
              <span className="text-slate-400">·</span>
              <span className="text-slate-600 truncate">
                {packConfig?.tagline || activePackMeta.tagline}
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[11px] font-medium text-slate-500">
                MCP Endpoint:
              </span>
              <div className="inline-flex items-center rounded border border-slate-200 bg-white">
                <code className="px-2 py-0.5 font-mono text-[11px] text-slate-800 select-all">
                  {mcpEndpointUrl}
                </code>
                <button
                  type="button"
                  onClick={() => void handleCopy(mcpEndpointUrl, "endpoint")}
                  className="inline-flex items-center gap-1 border-l border-slate-200 px-2 py-0.5 text-[11px] font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
                >
                  {copiedEndpoint ? (
                    <>
                      <Check className="h-3 w-3 text-emerald-600" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="h-3 w-3 text-slate-500" />
                      Copy
                    </>
                  )}
                </button>
              </div>
              <button
                type="button"
                onClick={() => setShowMcpSnippet((v) => !v)}
                className="inline-flex items-center gap-1 rounded border border-slate-200 bg-white px-2 py-0.5 text-[11px] font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
              >
                <Code2 className="h-3 w-3 text-slate-500" />
                Cursor / Claude JSON
                {showMcpSnippet ? (
                  <ChevronUp className="h-3 w-3" />
                ) : (
                  <ChevronDown className="h-3 w-3" />
                )}
              </button>
            </div>
          </div>
        </div>

        {/* Collapsible Cursor / Claude Desktop MCP JSON Drawer */}
        {showMcpSnippet && (
          <div className="border-t border-slate-200 bg-white">
            <div className="mx-auto max-w-[1440px] px-4 sm:px-5 py-3">
              <div className="flex items-center justify-between gap-2 mb-2">
                <div>
                  <h3 className="text-xs font-semibold text-slate-900">
                    Cursor & Claude Desktop Streamable HTTP MCP Configuration ({packId})
                  </h3>
                  <p className="text-[11px] text-slate-500">
                    Zero-307 mounted endpoint. Bind directly in Cursor MCP settings or
                    Claude Desktop config to route tool calls through AgentAirlock.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => void handleCopy(mcpSnippetJson, "snippet")}
                  className="inline-flex items-center gap-1 rounded border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100 cursor-pointer"
                >
                  {copiedSnippet ? (
                    <>
                      <Check className="h-3.5 w-3.5 text-emerald-600" />
                      Copied JSON
                    </>
                  ) : (
                    <>
                      <Copy className="h-3.5 w-3.5" />
                      Copy JSON
                    </>
                  )}
                </button>
              </div>
              <pre className="rounded-md border border-slate-200 bg-slate-900 p-3 font-mono text-xs text-slate-100 overflow-x-auto">
                {mcpSnippetJson}
              </pre>
            </div>
          </div>
        )}

        {/* Collapsible BYOK Drawer (Strictly React Memory State) */}
        {showByokDrawer && (
          <div className="border-t border-slate-200 bg-blue-50/35">
            <div className="mx-auto max-w-[1440px] px-4 sm:px-5 py-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <div className="flex items-center gap-2">
                  <KeyRound className="h-4 w-4 text-blue-700" />
                  <span className="text-xs font-semibold text-slate-900">
                    Bring Your Own Key (BYOK) & Execution Mode Controls
                  </span>
                  <span className="rounded border border-slate-200 bg-white px-1.5 py-0.5 font-mono text-[10px] text-slate-600">
                    React RAM only · Never persisted
                  </span>
                </div>
                <label className="inline-flex items-center gap-2 rounded border border-amber-200 bg-amber-50 px-2.5 py-1 text-xs font-medium text-amber-900 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={byok.simulate429}
                    onChange={(e) => {
                      const checked = e.target.checked;
                      setLastExecutionMode(null);
                      setByok((prev) => ({ ...prev, simulate429: checked }));
                    }}
                    className="h-3.5 w-3.5 rounded border-amber-400 text-amber-700 focus:ring-amber-600"
                  />
                  Simulate 429 Fallback
                </label>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <div>
                  <label
                    htmlFor="byok-provider"
                    className="block text-xs font-medium text-slate-700 mb-1"
                  >
                    X-LLM-Provider
                  </label>
                  <select
                    id="byok-provider"
                    value={byok.provider}
                    onChange={(e) =>
                      handleProviderChange(e.target.value as LlmProvider)
                    }
                    className="w-full rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/15"
                  >
                    <option value="">Deterministic Simulation (No Key)</option>
                    <option value="openai">openai</option>
                    <option value="anthropic">anthropic</option>
                    <option value="gemini">gemini</option>
                  </select>
                </div>

                <div>
                  <label
                    htmlFor="byok-model"
                    className="block text-xs font-medium text-slate-700 mb-1"
                  >
                    X-LLM-Model
                  </label>
                  <input
                    id="byok-model"
                    type="text"
                    value={byok.model}
                    disabled={!byok.provider}
                    onChange={(e) =>
                      setByok((prev) => ({ ...prev, model: e.target.value }))
                    }
                    placeholder={
                      byok.provider
                        ? DEFAULT_PROVIDER_MODELS[byok.provider]
                        : "Deterministic Tier-0 Engine"
                    }
                    className="w-full rounded-md border border-slate-200 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 disabled:bg-slate-100 disabled:text-slate-500 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/15"
                  />
                </div>

                <div>
                  <label
                    htmlFor="byok-key"
                    className="block text-xs font-medium text-slate-700 mb-1"
                  >
                    X-LLM-Key (stripped at ASGI edge)
                  </label>
                  <div className="relative">
                    <input
                      id="byok-key"
                      type={showApiKey ? "text" : "password"}
                      value={byok.apiKey}
                      disabled={!byok.provider}
                      autoComplete="off"
                      onChange={(e) => {
                        setLastExecutionMode(null);
                        setByok((prev) => ({ ...prev, apiKey: e.target.value }));
                      }}
                      placeholder={
                        byok.provider
                          ? `Enter ${byok.provider} API key...`
                          : "Select provider to enable BYOK"
                      }
                      className="w-full rounded-md border border-slate-200 bg-white pl-2.5 pr-8 py-1.5 font-mono text-xs text-slate-900 disabled:bg-slate-100 disabled:text-slate-500 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/15"
                    />
                    <button
                      type="button"
                      disabled={!byok.provider}
                      onClick={() => setShowApiKey((v) => !v)}
                      aria-label={showApiKey ? "Hide API key" : "Show API key"}
                      className="absolute right-2 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-600 disabled:opacity-40"
                    >
                      {showApiKey ? (
                        <EyeOff className="h-3.5 w-3.5" />
                      ) : (
                        <Eye className="h-3.5 w-3.5" />
                      )}
                    </button>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Primary Workspace Navigation Tabs */}
        <div className="border-t border-slate-200 bg-white">
          <div className="mx-auto max-w-[1440px] px-4 sm:px-5">
            <nav aria-label="Workspace views" className="-mb-px flex items-center gap-1 overflow-x-auto">
              {tabs.map((tab) => {
                const Icon = tab.icon;
                const active = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => selectTab(tab.id)}
                    className={`inline-flex items-center gap-2 border-b-2 px-3.5 py-2.5 text-xs font-semibold whitespace-nowrap transition-colors cursor-pointer ${
                      active
                        ? "border-blue-700 text-blue-700"
                        : "border-transparent text-slate-600 hover:border-slate-300 hover:text-slate-900"
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" strokeWidth={1.75} />
                    {tab.label}
                  </button>
                );
              })}
            </nav>
          </div>
        </div>
      </header>

      {/* Main Workspace Canvas */}
      <main className="mx-auto w-full max-w-[1440px] flex-1 px-4 sm:px-5 py-5 space-y-4">
        {readyError && (
          <ErrorBanner
            error={readyError}
            onDismiss={() => setReadyError(null)}
            titleOverride="Backend readiness probe (/ready) failed"
          />
        )}
        {packError && !readyError && (
          <ErrorBanner
            error={packError}
            onDismiss={() => setPackError(null)}
            titleOverride={`Failed to load domain pack "${packId}"`}
          />
        )}

        <div className={activeTab === "wire" ? "block" : "hidden"}>
          <WireInspector
            key={`wire-${packId}`}
            packId={packId}
            pack={packConfig?.pack_id === packId ? packConfig : null}
            sessionId={sessionId}
            sessionTainted={sessionTainted}
            isRotatingSession={isMintingSession}
            byok={byok}
            onExecutionModeChange={(mode) => setLastExecutionMode(mode)}
            onSessionTainted={(isTainted) => {
              if (isTainted) setSessionTainted(true);
            }}
            onRotateSession={() => void rotateSession()}
            onAuditMutated={() => setAuditRefreshSignal((n) => n + 1)}
            onOpenApprovalQueue={() => selectTab("queue")}
          />
        </div>

        <div className={activeTab === "pdf" ? "block" : "hidden"}>
          <PdfRedactor
            key={`pdf-${packId}`}
            packId={packId}
            pack={packConfig?.pack_id === packId ? packConfig : null}
            sessionId={sessionId}
            onSessionTainted={(isTainted) => {
              if (isTainted) setSessionTainted(true);
            }}
            onAuditMutated={() => setAuditRefreshSignal((n) => n + 1)}
          />
        </div>

        <div className={activeTab === "queue" ? "block" : "hidden"}>
          <ApprovalQueue
            packId={packId}
            sessionId={sessionId}
            refreshSignal={auditRefreshSignal}
            reviewerToken={reviewerToken}
            onReviewerTokenChange={setReviewerToken}
            reviewerId={reviewerId}
            onReviewerIdChange={setReviewerId}
          />
        </div>

        <div className={activeTab === "replay" ? "block" : "hidden"}>
          <PolicyReplay
            key={`replay-${packId}`}
            packId={packId}
            pack={packConfig?.pack_id === packId ? packConfig : null}
            sessionId={sessionId}
          />
        </div>
      </main>

      {/* Subtle Operational Footer */}
      <footer className="border-t border-slate-200 bg-white py-2.5">
        <div className="mx-auto max-w-[1440px] px-4 sm:px-5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500 font-mono">
          <span>
            AgentAirlock Static Console · Backend: {BACKEND_BASE_URL}
          </span>
          <span>
            Zero localStorage secret persistence · Pure static export (out/)
          </span>
        </div>
      </footer>
    </div>
  );
}
