"use client";

import { useCallback, useEffect, useState } from "react";
import {
  CheckCircle2,
  Eye,
  EyeOff,
  KeyRound,
  Link2,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import {
  AirlockApiError,
  decideWriteQueueItem,
  fetchAuditEvents,
  fetchWriteQueue,
  toAirlockApiError,
  verifyAuditChain,
} from "@/lib/api-client";
import type {
  AuditEvent,
  AuditVerifyResponse,
  PackId,
  QueueDecisionResponse,
  WriteQueueItem,
} from "@/lib/types";
import { ErrorBanner } from "@/components/shared/ErrorBanner";
import { StatusPill } from "@/components/shared/StatusPill";

interface ApprovalQueueProps {
  packId: PackId;
  sessionId: string | null;
  refreshSignal: number;
  reviewerToken: string;
  onReviewerTokenChange: (token: string) => void;
  reviewerId: string;
  onReviewerIdChange: (id: string) => void;
}

function truncateHash(hash: string | null | undefined, len = 12): string {
  if (!hash) return "—";
  if (hash.length <= len * 2) return hash;
  return `${hash.slice(0, len)}…${hash.slice(-6)}`;
}

function formatPreviewPayload(item: WriteQueueItem): string {
  const source = item.diff_preview ?? item.args_sanitized ?? item.payload_sanitized;
  if (!source) return "{}";
  if (typeof source === "string") {
    try {
      return JSON.stringify(JSON.parse(source), null, 2);
    } catch {
      return source;
    }
  }
  return JSON.stringify(source, null, 2);
}

export function ApprovalQueue({
  packId,
  sessionId,
  refreshSignal,
  reviewerToken,
  onReviewerTokenChange,
  reviewerId,
  onReviewerIdChange,
}: ApprovalQueueProps) {
  const [showToken, setShowToken] = useState<boolean>(false);
  const [decisionReason, setDecisionReason] = useState<string>(
    "Verified sanitized payload and business authorization.",
  );
  const [filterAllPacks, setFilterAllPacks] = useState<boolean>(false);

  const [queueItems, setQueueItems] = useState<WriteQueueItem[]>([]);
  const [auditEvents, setAuditEvents] = useState<AuditEvent[]>([]);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [busyItemId, setBusyItemId] = useState<string | null>(null);
  const [lastDecision, setLastDecision] = useState<QueueDecisionResponse | null>(null);

  const [verifyResult, setVerifyResult] = useState<AuditVerifyResponse | null>(null);
  const [isVerifying, setIsVerifying] = useState<boolean>(false);

  const [error, setError] = useState<AirlockApiError | null>(null);

  const refreshData = useCallback(async () => {
    setIsLoading(true);
    try {
      const targetPack = filterAllPacks ? undefined : packId;
      const [queueRes, auditRes] = await Promise.all([
        fetchWriteQueue(targetPack),
        fetchAuditEvents(targetPack, 50),
      ]);
      setQueueItems(queueRes.items ?? []);
      setAuditEvents(auditRes.events ?? []);
    } catch (err) {
      setError(toAirlockApiError(err));
    } finally {
      setIsLoading(false);
    }
  }, [packId, filterAllPacks]);

  useEffect(() => {
    const controller = new AbortController();
    const targetPack = filterAllPacks ? undefined : packId;

    const loadQueueAndAudit = async () => {
      try {
        const [queueRes, auditRes] = await Promise.all([
          fetchWriteQueue(targetPack, controller.signal),
          fetchAuditEvents(targetPack, 50, controller.signal),
        ]);
        setQueueItems(queueRes.items ?? []);
        setAuditEvents(auditRes.events ?? []);
      } catch (err) {
        const apiErr = toAirlockApiError(err);
        if (apiErr.code !== "REQUEST_ABORTED") {
          setError(apiErr);
        }
      }
    };

    void loadQueueAndAudit();
    return () => controller.abort();
  }, [packId, filterAllPacks, refreshSignal]);

  const handleDecision = async (item: WriteQueueItem, decision: "APPROVE" | "REJECT") => {
    setBusyItemId(item.id);
    setError(null);
    setLastDecision(null);

    try {
      const res = await decideWriteQueueItem(
        item.id,
        {
          decision,
          reviewer_id: reviewerId.trim() || "reviewer@airlock.local",
          reason:
            decisionReason.trim() ||
            (decision === "APPROVE"
              ? "Approved via Airlock Console"
              : "Rejected via Airlock Console"),
        },
        {
          reviewerToken,
          sessionId,
        },
      );
      setLastDecision(res);
      await refreshData();
    } catch (err) {
      const apiErr = toAirlockApiError(err);
      setError(apiErr);
      // On 410 VAULT_EXPIRED or 409 state change, refresh ledger to reflect backend transition
      if (apiErr.status === 410 || apiErr.status === 409) {
        await refreshData();
      }
    } finally {
      setBusyItemId(null);
    }
  };

  const handleVerifyChain = async () => {
    setIsVerifying(true);
    setError(null);
    try {
      const res = await verifyAuditChain();
      setVerifyResult(res);
    } catch (err) {
      setError(toAirlockApiError(err));
    } finally {
      setIsVerifying(false);
    }
  };

  const pendingCount = queueItems.filter(
    (item) => item.status.toUpperCase() === "PENDING",
  ).length;

  return (
    <div className="space-y-4">
      {/* Reviewer Auth Controls (Strictly React Memory) */}
      <section className="rounded-md border border-slate-200 bg-white p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-100">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Two-Phase Commit (2PC) Write Queue & Reviewer Authorization
            </h2>
            <p className="text-xs text-slate-500">
              Staged mutations require an authenticated reviewer token held strictly in browser
              memory. Approvals fail closed with HTTP 410 VAULT_EXPIRED if ephemeral PII tokens expire.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <label className="inline-flex items-center gap-1.5 text-xs text-slate-600 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={filterAllPacks}
                onChange={(e) => setFilterAllPacks(e.target.checked)}
                className="h-3.5 w-3.5 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
              />
              Show all packs
            </label>
            <button
              type="button"
              onClick={() => void refreshData()}
              disabled={isLoading}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${isLoading ? "animate-spin" : ""}`} />
              Refresh
            </button>
          </div>
        </div>

        <div className="mt-3 grid grid-cols-1 md:grid-cols-12 gap-3">
          <div className="md:col-span-4">
            <div className="flex items-center justify-between mb-1">
              <label
                htmlFor="airlock-reviewer-token"
                className="inline-flex items-center gap-1 text-xs font-medium text-slate-700"
              >
                <KeyRound className="h-3.5 w-3.5 text-slate-400" />
                X-Reviewer-Token (memory only)
              </label>
              <button
                type="button"
                onClick={() => onReviewerTokenChange("dev-reviewer-token")}
                className="font-mono text-[10px] text-blue-700 hover:underline cursor-pointer"
              >
                Fill local dev default
              </button>
            </div>
            <div className="relative">
              <input
                id="airlock-reviewer-token"
                type={showToken ? "text" : "password"}
                value={reviewerToken}
                onChange={(e) => onReviewerTokenChange(e.target.value)}
                autoComplete="off"
                placeholder="Enter reviewer token..."
                className="w-full rounded-md border border-slate-200 bg-white pl-2.5 pr-8 py-1.5 font-mono text-xs text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/15"
              />
              <button
                type="button"
                onClick={() => setShowToken((v) => !v)}
                aria-label={showToken ? "Hide reviewer token" : "Show reviewer token"}
                className="absolute right-2 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-600"
              >
                {showToken ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
              </button>
            </div>
            <p className="mt-1 text-[11px] text-slate-500">
              Local dev default: <code className="text-slate-700">dev-reviewer-token</code>
            </p>
          </div>

          <div className="md:col-span-3">
            <label
              htmlFor="airlock-reviewer-id"
              className="block text-xs font-medium text-slate-700 mb-1"
            >
              Reviewer ID
            </label>
            <input
              id="airlock-reviewer-id"
              type="text"
              value={reviewerId}
              onChange={(e) => onReviewerIdChange(e.target.value)}
              className="w-full rounded-md border border-slate-200 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/15"
            />
          </div>

          <div className="md:col-span-5">
            <label
              htmlFor="airlock-decision-reason"
              className="block text-xs font-medium text-slate-700 mb-1"
            >
              Audit decision reason
            </label>
            <input
              id="airlock-decision-reason"
              type="text"
              value={decisionReason}
              onChange={(e) => setDecisionReason(e.target.value)}
              className="w-full rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/15"
            />
          </div>
        </div>
      </section>

      {/* Error Banner (403, 409, 410 VAULT_EXPIRED) */}
      <ErrorBanner error={error} context="approval" onDismiss={() => setError(null)} />

      {/* Decision Confirmation & Detokenized Preview */}
      {lastDecision && (
        <section className="rounded-md border border-emerald-200 bg-emerald-50/70 p-4 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <CheckCircle2 className="h-4 w-4 text-emerald-700" />
              <span className="text-xs font-semibold text-emerald-900">
                2PC decision committed atomically ({lastDecision.item.id})
              </span>
              <StatusPill value={lastDecision.item.status} size="xs" />
            </div>
            <span className="font-mono text-[11px] text-emerald-800">
              audit hash: {truncateHash(lastDecision.audit_event?.event_hash, 10)}
            </span>
          </div>
          {lastDecision.detokenized_execution_preview && (
            <div>
              <div className="text-[11px] font-medium text-emerald-900 mb-1">
                Authorized reviewer detokenized execution preview (suppressed PII types remain masked)
              </div>
              <pre className="rounded border border-emerald-200 bg-white p-2.5 font-mono text-[11px] text-slate-800 overflow-x-auto">
                {typeof lastDecision.detokenized_execution_preview === "string"
                  ? lastDecision.detokenized_execution_preview
                  : JSON.stringify(lastDecision.detokenized_execution_preview, null, 2)}
              </pre>
            </div>
          )}
        </section>
      )}

      {/* Write Queue List */}
      <section className="rounded-md border border-slate-200 bg-white">
        <div className="flex items-center justify-between gap-2 border-b border-slate-200 bg-slate-50/70 px-4 py-2.5">
          <div className="flex items-center gap-2">
            <h3 className="text-xs font-semibold text-slate-900">
              Staged Write Queue ({queueItems.length})
            </h3>
            {pendingCount > 0 && (
              <span className="rounded border border-amber-200 bg-amber-50 px-1.5 py-0.5 font-mono text-[11px] font-medium text-amber-800">
                {pendingCount} pending
              </span>
            )}
          </div>
          <span className="font-mono text-[11px] text-slate-500">
            Scope: {filterAllPacks ? "all packs" : packId}
          </span>
        </div>

        {queueItems.length === 0 ? (
          <div className="p-6 text-center space-y-1">
            <p className="text-xs font-medium text-slate-700">
              No staged write items for {filterAllPacks ? "any pack" : packId}.
            </p>
            <p className="text-xs text-slate-500">
              Trigger an over-threshold write or tainted bounded write in the Wire Proof
              Inspector to stage an atomic 2PC approval item.
            </p>
          </div>
        ) : (
          <div className="divide-y divide-slate-200">
            {queueItems.map((item) => {
              const isPending = item.status.toUpperCase() === "PENDING";
              const isBusy = busyItemId === item.id;
              return (
                <div key={item.id} className="p-4 space-y-3">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="space-y-1 min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <StatusPill value={item.status} />
                        {item.tainted_source && (
                          <StatusPill value="TAINTED_SOURCE" size="xs" />
                        )}
                        <span className="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 font-mono text-[11px] font-medium text-slate-700">
                          {item.pack_id}
                        </span>
                        <span className="font-mono text-xs font-semibold text-slate-900">
                          {item.tool_name}
                        </span>
                        {item.rule_id && (
                          <span className="font-mono text-[11px] text-slate-500">
                            {item.rule_id}
                          </span>
                        )}
                      </div>
                      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-[11px] text-slate-500">
                        <span>id: {item.id}</span>
                        <span>key: {item.idempotency_key}</span>
                        <span>created: {item.created_at}</span>
                        {item.decided_by && <span>decided_by: {item.decided_by}</span>}
                      </div>
                    </div>

                    <div className="flex items-center gap-2 shrink-0">
                      <button
                        type="button"
                        disabled={!isPending || isBusy}
                        onClick={() => void handleDecision(item, "APPROVE")}
                        className="inline-flex items-center gap-1.5 rounded-md border border-emerald-300 bg-emerald-50 px-3 py-1.5 text-xs font-semibold text-emerald-800 hover:bg-emerald-100 disabled:opacity-40 cursor-pointer"
                      >
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        Approve
                      </button>
                      <button
                        type="button"
                        disabled={!isPending || isBusy}
                        onClick={() => void handleDecision(item, "REJECT")}
                        className="inline-flex items-center gap-1.5 rounded-md border border-rose-300 bg-rose-50 px-3 py-1.5 text-xs font-semibold text-rose-800 hover:bg-rose-100 disabled:opacity-40 cursor-pointer"
                      >
                        <XCircle className="h-3.5 w-3.5" />
                        Reject
                      </button>
                    </div>
                  </div>

                  <div className="rounded border border-slate-200 bg-slate-50/70 p-2.5">
                    <div className="text-[11px] font-medium text-slate-600 mb-1">
                      Sanitized diff preview (zero raw PII persisted)
                    </div>
                    <pre className="font-mono text-[11px] text-slate-800 overflow-x-auto whitespace-pre-wrap break-words">
                      {formatPreviewPayload(item)}
                    </pre>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* Live Audit Ledger & Cryptographic Integrity Panel */}
      <section className="rounded-md border border-slate-200 bg-white">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-slate-50/70 px-4 py-2.5">
          <div className="flex items-center gap-2">
            <Link2 className="h-4 w-4 text-slate-600" />
            <h3 className="text-xs font-semibold text-slate-900">
              Tamper-evident SHA-256 Audit Ledger ({auditEvents.length} recent rows)
            </h3>
          </div>
          <button
            type="button"
            onClick={() => void handleVerifyChain()}
            disabled={isVerifying}
            className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50 cursor-pointer"
          >
            <ShieldCheck className="h-3.5 w-3.5" />
            {isVerifying ? "Verifying SHA-256 Chain..." : "Verify Audit Hash Chain"}
          </button>
        </div>

        {/* Chain Verification Banner */}
        {verifyResult && (
          <div
            className={`mx-4 mt-3 rounded-md border px-3.5 py-2.5 text-xs flex flex-wrap items-center justify-between gap-2 ${
              verifyResult.valid
                ? "border-emerald-200 bg-emerald-50 text-emerald-900"
                : "border-rose-300 bg-rose-50 text-rose-900"
            }`}
          >
            <div className="flex items-center gap-2">
              {verifyResult.valid ? (
                <ShieldCheck className="h-4 w-4 text-emerald-700 shrink-0" />
              ) : (
                <ShieldAlert className="h-4 w-4 text-rose-700 shrink-0" />
              )}
              <span className="font-semibold">
                {verifyResult.valid
                  ? `Hash chain intact — ${verifyResult.checked_rows} rows cryptographically verified`
                  : `Hash chain corruption detected at seq #${verifyResult.corrupted_seq ?? "?"}`}
              </span>
              {verifyResult.reason && (
                <span className="font-mono text-[11px] opacity-90">
                  ({verifyResult.reason})
                </span>
              )}
            </div>
            <span className="font-mono text-[11px]">
              head_hash: {truncateHash(verifyResult.head_hash, 12)}
            </span>
          </div>
        )}

        <div className="p-4">
          <div className="overflow-x-auto rounded border border-slate-200 max-h-96">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-50 text-slate-600 font-medium">
                <tr>
                  <th className="px-2.5 py-2">Seq</th>
                  <th className="px-2.5 py-2">Decision</th>
                  <th className="px-2.5 py-2">Pack / Action</th>
                  <th className="px-2.5 py-2">Rule ID</th>
                  <th className="px-2.5 py-2">SHA-256 Chain (prev → event)</th>
                  <th className="px-2.5 py-2">Traceparent</th>
                  <th className="px-2.5 py-2">Timestamp</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white font-mono text-[11px]">
                {auditEvents.map((ev, idx) => (
                  <tr
                    key={ev.event_hash || ev.id || idx}
                    className="hover:bg-slate-50/60"
                  >
                    <td className="px-2.5 py-2 text-slate-500 whitespace-nowrap">
                      {ev.seq !== undefined ? `#${ev.seq}` : "—"}
                    </td>
                    <td className="px-2.5 py-2 whitespace-nowrap">
                      <StatusPill value={ev.decision} size="xs" />
                    </td>
                    <td className="px-2.5 py-2 whitespace-nowrap text-slate-800">
                      <span className="text-slate-500">{ev.pack_id}/</span>
                      <span className="font-semibold">{ev.action_type}</span>
                    </td>
                    <td className="px-2.5 py-2 text-slate-700 whitespace-nowrap">
                      {ev.rule_id}
                    </td>
                    <td
                      className="px-2.5 py-2 text-slate-600 whitespace-nowrap"
                      title={`prev: ${ev.prev_hash}\nevent: ${ev.event_hash}`}
                    >
                      <span className="text-slate-400">
                        {truncateHash(ev.prev_hash, 6)}
                      </span>
                      <span className="mx-1 text-slate-400">→</span>
                      <span className="text-slate-900 font-medium">
                        {truncateHash(ev.event_hash, 8)}
                      </span>
                    </td>
                    <td className="px-2.5 py-2 text-slate-500 whitespace-nowrap">
                      {truncateHash(ev.traceparent, 12)}
                    </td>
                    <td className="px-2.5 py-2 text-slate-500 whitespace-nowrap">
                      {ev.created_at}
                    </td>
                  </tr>
                ))}
                {auditEvents.length === 0 && (
                  <tr>
                    <td colSpan={7} className="px-3 py-4 text-center text-slate-500 font-sans">
                      No audit ledger rows recorded yet. Run a simulation or MCP tool call.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
}
