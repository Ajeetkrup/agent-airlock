"use client";

import { useEffect, useState } from "react";
import { ClipboardCheck, History, KeyRound, RefreshCw, ShieldCheck } from "lucide-react";
import { actionName, isValidPackId, PACK_META } from "@/lib/pack-meta";
import { Button, CopyButton, Disclosure, JsonView, Secret } from "../shared/Controls";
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
import { OriginChip } from "@/components/shared/TaintProvenance";

interface ApprovalQueueProps {
  packId: PackId;
  sessionId: string | null;
  busy: boolean;
  onBusy: (busy: boolean) => void;
  history: boolean;
  onHistoryChange: (show: boolean) => void;
  refreshSignal: number;
  reviewerToken: string;
  onReviewerTokenChange: (token: string) => void;
  reviewerId: string;
  onReviewerIdChange: (id: string) => void;
}


function scenario(id: string) {
  return isValidPackId(id) ? PACK_META[id].label : id;
}

function when(date: string) {
  return new Date(date).toLocaleString();
}

function eventName(event: AuditEvent) {
  let payload = event.payload_sanitized;
  if (typeof payload === "string") {
    try { payload = JSON.parse(payload); } catch { /* Some events only have text. */ }
  }
  if (payload && typeof payload === "object" && typeof payload.tool_name === "string") {
    return actionName(payload.tool_name);
  }
  return event.action_type.replaceAll("_", " ").toLowerCase();
}

const fieldLabels: Record<string, string> = {
  vendor_id: "Vendor", invoice_ref: "Invoice", amount: "Amount", currency: "Currency",
  subject_code: "Participant", site_code: "Study site", visit_code: "Visit",
  report_id: "Report", cost_center: "Cost center", incident_id: "Incident",
  service_name: "Service", destination_iban: "Recipient bank account", destination_uri: "Destination",
};

function extractTaintOrigins(item: WriteQueueItem): string[] {
  let preview = item.diff_preview;
  if (typeof preview === "string") {
    try {
      preview = JSON.parse(preview);
    } catch {
      return [];
    }
  }
  if (preview && typeof preview === "object") {
    const origins = (preview as Record<string, unknown>).taint_origins;
    if (Array.isArray(origins)) {
      return origins.filter((v): v is string => typeof v === "string" && v.length > 0);
    }
  }
  return [];
}

function ChangeSummary({item}: {item: WriteQueueItem}) {
  const values = item.args_sanitized;
  if (!values || typeof values !== "object" || !Object.keys(values).length) {
    return <JsonView value={item.diff_preview || item.payload_sanitized}/>;
  }
  return <dl className="change-summary">
    {Object.entries(values).map(([name, value]) => <div key={name}>
      <dt>{fieldLabels[name] ?? name.replaceAll("_", " ")}</dt>
      <dd>{value != null && typeof value === "object" ? <JsonView value={value}/> : String(value ?? "—")}</dd>
    </div>)}
  </dl>;
}

export function ApprovalQueue({
  packId, sessionId, refreshSignal, reviewerToken, onReviewerTokenChange,
  reviewerId, onReviewerIdChange, busy, onBusy, history, onHistoryChange,
}: ApprovalQueueProps) {
  const [reason, setReason] = useState("");
  const [all, setAll] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const [queue, setQueue] = useState<WriteQueueItem[]>([]);
  const [events, setEvents] = useState<AuditEvent[]>([]);
  const [last, setLast] = useState<QueueDecisionResponse | null>(null);
  const [verified, setVerified] = useState<AuditVerifyResponse | null>(null);
  const [verifying, setVerifying] = useState(false);
  const [error, setError] = useState<AirlockApiError | null>(null);
  const [loaded, setLoaded] = useState("");
  const scope = all ? undefined : packId;
  const version = [scope, refresh, refreshSignal].join("-");
  const loading = loaded !== version;

  useEffect(() => {
    if (!sessionId || !refreshSignal) return;
    const controller = new AbortController();
    const {signal} = controller;
    Promise.all([fetchWriteQueue(scope, signal), fetchAuditEvents(scope, 50, signal)])
      .then(([items, activity]) => {
        if (signal.aborted) return;
        setQueue(items.items);
        setEvents(activity.events);
        setVerified(null);
      }).catch(err => {
        if (!signal.aborted) {
          setQueue([]);
          setEvents([]);
          setError(toAirlockApiError(err));
        }
      }).finally(() => {if (!signal.aborted) setLoaded(version);});
    return () => controller.abort();
  }, [scope, sessionId, version, refreshSignal]);

  const pending = queue.filter(item => item.status === "PENDING");
  const past = queue.filter(item => item.status !== "PENDING");

  async function decide(item: WriteQueueItem, decision: "APPROVE" | "REJECT") {
    if (busy || !reviewerToken.trim()) return;
    onBusy(true);
    setError(null);
    setLast(null);
    try {
      const result = await decideWriteQueueItem(item.id, {
        decision, reviewer_id: reviewerId.trim() || "reviewer@airlock.local",
        reason: reason.trim() || (decision === "APPROVE" ? "Approved in the playground" : "Rejected in the playground"),
      }, { reviewerToken, sessionId });
      setLast(result);
      setReason("");
      setRefresh(n => n+1);
    } catch (err) {
      const failure = toAirlockApiError(err);
      setError(failure);
      if ([409,410].includes(failure.status)) setRefresh(n => n+1);
    } finally { onBusy(false); }
  }

  async function verify() {
    setVerified(null);
    setVerifying(true);
    setError(null);
    try { setVerified(await verifyAuditChain()); }
    catch (err) { setError(toAirlockApiError(err)); }
    finally { setVerifying(false); }
  }

  function changeView(showHistory: boolean) {
    onHistoryChange(showHistory);
    setError(null);
    setLast(null);
  }

  return <div className="stack">
    <div className="between">
      <div className="segments">
        <Button aria-pressed={!history} onClick={() => changeView(false)} title="Review changes that need a person’s decision">
          <ClipboardCheck/>Pending review{loading ? "" : " (" + pending.length + ")"}
        </Button>
        <Button aria-pressed={history} onClick={() => changeView(true)} title="See recent decisions and verify the activity history">
          <History/>History
        </Button>
      </div>
      <div className="row">
        <label className="check"><input type="checkbox" checked={all} disabled={busy} onChange={e => {
          setAll(e.target.checked); setLast(null); setError(null);
        }}/>All scenarios</label>
        <Button className="secondary" disabled={busy || !sessionId} title="Get the latest pending changes and decisions"
          onClick={() => {setError(null); setRefresh(n => n+1);}}><RefreshCw/>Refresh</Button>
      </div>
    </div>
    <ErrorBanner error={error} context="approval" onDismiss={() => setError(null)}/>
    {last && <div className="panel pad stack" role="status">
      <div className="between"><h3>{actionName(last.item.tool_name)} <StatusPill value={last.item.status}/></h3>
        <Button title="Clear this confirmation and its preview" className="link" onClick={() => setLast(null)}>Dismiss</Button>
      </div>
      <Disclosure label="Decision record" title="Show the saved decision, reviewer and event details">
        <JsonView value={last.item}/><JsonView value={last.audit_event}/>
      </Disclosure>
      {last.detokenized_execution_preview != null &&
        <Disclosure label="Reviewer preview" title="Reveal the private fields this reviewer is allowed to see">
          <JsonView value={last.detokenized_execution_preview}/>
        </Disclosure>}
    </div>}
    {loading ? <p role="status">Loading activity…</p> : history ? <section className="panel">
      <div className="panel-head">
        <h2><History/>Recent activity</h2>
        <Button className="secondary" title="Check the links and hashes of all saved decisions across every scenario" disabled={verifying}
          onClick={verify}><ShieldCheck/>{verifying ? "Checking…" : "Verify history"}</Button>
      </div>
      <div className="pad stack">
        {verified && <div className={"notice " + (verified.valid ? "good" : "bad")} role="status">
          <div className="grow">
            <strong>{verified.valid ? "History is intact" : "The history check failed"}</strong>
            <p>Checked {verified.checked_rows} records across all scenarios.</p>
            {!verified.valid && <p>Record {verified.corrupted_seq} · {verified.reason}</p>}
            <Disclosure label="Verification details" title="Show the most recent hash and verification result"><JsonView value={verified}/></Disclosure>
          </div>
        </div>}
        <p>Showing up to 50 recent events. Open an event to inspect its record.</p>
        <div className="folds">
          {events.map(event => <Disclosure key={event.event_hash} title="Inspect the activity record, request reference and hash" label={
            <span className="event"><StatusPill value={event.decision}/><span>{eventName(event)}<small>{scenario(event.pack_id)}</small></span><small>{when(event.created_at)}</small></span>
          }>
            <JsonView value={event}/><CopyButton value={event.event_hash} label="event hash"/>
          </Disclosure>)}
          {!events.length && !error && <p>No activity yet. Run a request to record a decision.</p>}
        </div>
        <Disclosure label={"Previous reviews (" + past.length + ")"} title="Inspect previously approved, rejected or expired changes">
          {past.map(item => <Disclosure key={item.id} title="Show the saved change and reviewer decision"
            label={<><StatusPill value={item.status}/>{actionName(item.tool_name)} · {when(item.created_at)}</>}>
            <JsonView value={item.diff_preview}/><JsonView value={item}/>
          </Disclosure>)}
          {!past.length && <p>No previous reviews in this selection.</p>}
        </Disclosure>
      </div>
    </section> : <div className="review-grid">
      <section className="panel">
        <div className="panel-head"><h2><ClipboardCheck/>Pending changes</h2></div>
        {!pending.length && !error && <div className="empty"><ClipboardCheck/><h3>No changes waiting</h3>
          <p>Run an example that needs review, such as a large bank payment. It will appear here.</p>
        </div>}
        {pending.map(item => {
          const origins = extractTaintOrigins(item);
          return <article key={item.id} className="pad stack review-item">
          <div className="between">
            <h3>{actionName(item.tool_name)}</h3>
            {item.tainted_source && <div className="row compact-chips">
              <StatusPill value="TAINTED_SOURCE"/>
              {origins.map(origin => <OriginChip key={origin} origin={origin}/>)}
            </div>}
          </div>
          <small>{scenario(item.pack_id)} · {when(item.created_at)}</small>
          <ChangeSummary item={item}/>
          <Disclosure label="Request details" title="Inspect the action data, request ID and rule that required review">
            <JsonView value={item}/>
          </Disclosure>
          <div className="row">
            <Button className="primary" title={reviewerToken.trim() ? "Approve this change and record your decision" : "Enter a reviewer token first"}
              disabled={busy || !reviewerToken.trim()} onClick={() => decide(item,"APPROVE")}>Approve</Button>
            <Button className="secondary reject" title={reviewerToken.trim() ? "Reject this change and record your decision" : "Enter a reviewer token first"}
              disabled={busy || !reviewerToken.trim()} onClick={() => decide(item,"REJECT")}>Reject</Button>
            {!reviewerToken.trim() && <small>Enter a reviewer token to decide.</small>}
          </div>
        </article>;})}
      </section>
      <section className="panel">
        <div className="panel-head"><h2><KeyRound/>Reviewer access</h2></div>
        <fieldset disabled={busy} className="pad stack">
          <Secret id="review-token" label="Reviewer token" value={reviewerToken} onChange={onReviewerTokenChange}
            placeholder="Enter the server’s reviewer token"/>
          <div><Button className="link" title="Fill in the sample reviewer token from the local setup guide" onClick={() => onReviewerTokenChange("dev-reviewer-token")}>Use local demo token</Button></div>
          <label className="field">Reviewer ID<input value={reviewerId} maxLength={128} onChange={e => onReviewerIdChange(e.target.value)}/></label>
          <label className="field">Reason for the next decision
            <textarea rows={3} maxLength={500} placeholder="Optional. Leave out private details." value={reason} onChange={e => setReason(e.target.value)}/>
          </label>
          <small>The reviewer ID and reason become part of the history. The token stays in page memory.</small>
        </fieldset>
      </section>
    </div>}
  </div>;
}
