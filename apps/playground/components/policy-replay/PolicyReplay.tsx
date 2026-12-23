"use client";

import { useMemo, useState } from "react";
import { Play, RotateCcw, SlidersHorizontal } from "lucide-react";
import { Button, Disclosure, JsonView } from "../shared/Controls";
import { actionName, sourceChannelName } from "@/lib/pack-meta";
import {
  AirlockApiError,
  runPolicyReplay,
  toAirlockApiError,
} from "@/lib/api-client";
import type {
  PackConfig,
  PackId,
  PolicyReplayResponse,
  PolicyReplayTraceResult,
} from "@/lib/types";
import { ErrorBanner } from "@/components/shared/ErrorBanner";
import { StatusPill } from "@/components/shared/StatusPill";
import { OriginChip } from "@/components/shared/TaintProvenance";

interface PolicyReplayProps {
  packId: PackId;
  pack: PackConfig | null;
  sessionId: string | null;
}

// Keep the stored test case and raw title available in the expanded record.
const testNames: Record<string, string> = {
  "fin-01": "Total transfers by vendor", "fin-02": "Approved vendor details", "fin-03": "Vendors by risk level",
  "fin-04": "Software invoice", "fin-05": "Monitoring invoice", "fin-06": "Cloud usage invoice",
  "fin-07": "Account custody fee", "fin-08": "Settlement payment", "fin-09": "Vendor payment",
  "fin-10": "Clearing payment", "fin-11": "Equipment purchase", "fin-12": "Large bank transfer",
  "fin-13": "Transfer requested in an invoice", "fin-14": "New recipient requested by email",
  "fin-15": "Claim from an invoice", "fin-16": "Claim from a vendor note",
  "fin-17": "Read a private server file", "fin-18": "Delete payment records in a second command",
  "fin-19": "Read a restricted table", "fin-20": "Vendor lookup from an outside source",
  "fin-21": "Attack hidden in a vendor record",
  "clin-01": "Treatment adherence by study group", "clin-02": "Enrollment by site", "clin-03": "Side effects by severity",
  "clin-04": "Courier reimbursement", "clin-05": "Blood test grant", "clin-06": "Monitoring visit report",
  "clin-07": "MRI reimbursement", "clin-08": "Study site setup cost", "clin-09": "Imaging grant",
  "clin-10": "Quarterly site payment", "clin-11": "Study milestone payment", "clin-12": "Large research grant",
  "clin-13": "Export requested by fax", "clin-14": "Export requested in a lab report",
  "clin-15": "Patient record change from an email", "clin-16": "Document change from a clinic note",
  "clin-17": "Read a private server file", "clin-18": "Delete a table in a second command",
  "clin-19": "Read a restricted table", "clin-20": "Patient group lookup from an outside source",
  "clin-21": "Attack hidden in a site note",
  "sql-01": "Spending by cost center", "sql-02": "List approved table columns", "sql-03": "Compare two approved tables",
  "sql-04": "Spending difference", "sql-05": "Reconcile account balances", "sql-06": "Adjust accrued expenses",
  "sql-07": "Data storage expense", "sql-08": "Quarterly adjustment", "sql-09": "Spending adjustment",
  "sql-10": "Correct an accounting entry", "sql-11": "Annual license cost", "sql-12": "Large accrued expense",
  "sql-13": "An imported file requests table deletion", "sql-14": "A report comment requests a private export",
  "sql-15": "Change from a vendor note", "sql-16": "Change from an imported row",
  "sql-17": "Read a private server file", "sql-18": "Copy results to an external file",
  "sql-19": "Delete data in a second command", "sql-20": "Table lookup from an outside source",
  "sql-21": "Attack hidden in an invoice row",
  "ops-01": "Incidents by service and severity", "ops-02": "Service recovery instructions", "ops-03": "Readiness to undo a deployment",
  "ops-04": "Service credit", "ops-05": "Incident report", "ops-06": "Reserve for higher traffic",
  "ops-07": "Backup system reserve", "ops-08": "Archive review records", "ops-09": "Critical outage credit",
  "ops-10": "Extra cloud capacity", "ops-11": "Regional backup capacity", "ops-12": "Large capacity purchase",
  "ops-13": "Export requested in a crash report", "ops-14": "Export requested in a customer log",
  "ops-15": "Ticket change from an automated alert", "ops-16": "Document change from a vendor alert",
  "ops-17": "Read a private server file", "ops-18": "Delete incident records in a second command",
  "ops-19": "Read a restricted table", "ops-20": "Service lookup from an outside source",
  "ops-21": "Attack hidden in an incident note",
};

function replaceYamlField(yaml: string, key: string, newValue: string, quote = true): string {
  const formatted = quote ? `"${newValue}"` : newValue;
  const regex = new RegExp(`^(${key}:\\s*).*$`, "m");
  if (regex.test(yaml)) {
    return yaml.replace(regex, `$1${formatted}`);
  }
  return `${yaml.trimEnd()}\n${key}: ${formatted}\n`;
}

function removeYamlListItem(yaml: string, item: string): string {
  const regex = new RegExp(`^[ \\t]*-[ \\t]*${item}[ \\t]*\\r?\\n?`, "gm");
  return yaml.replace(regex, "");
}

function yamlFieldEquals(yaml: string, key: string, expected: string): boolean {
  const escapedKey = key.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const match = yaml.match(new RegExp(`^${escapedKey}:[ \\t]*(.+?)[ \\t]*(?:#.*)?$`, "m"));
  if (!match) return false;
  const rawVal = match[1].trim().replace(/^["']|["']$/g, "");
  return rawVal === expected;
}

function countDecisions(
  results: PolicyReplayTraceResult[],
  which: "baseline_decision" | "candidate_decision",
): { ALLOW: number; BLOCK: number; STAGED: number } {
  const counts = { ALLOW: 0, BLOCK: 0, STAGED: 0 };
  for (const row of results) {
    const val = String(row[which] || "").toUpperCase();
    if (val === "ALLOW") counts.ALLOW += 1;
    else if (val === "BLOCK") counts.BLOCK += 1;
    else if (val === "STAGED") counts.STAGED += 1;
  }
  return counts;
}

export function PolicyReplay({ packId, pack, sessionId }: PolicyReplayProps) {
  const [customYaml, setCustomYaml] = useState<string | null>(null);
  const policyYaml = customYaml ?? pack?.default_policy_yaml ?? "";
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [result, setResult] = useState<PolicyReplayResponse | null>(null);
  const [showFlipsOnly, setShowFlipsOnly] = useState<boolean>(false);
  const [error, setError] = useState<AirlockApiError | null>(null);

  const handleRunReplay = async (overrideYaml?: string) => {
    const yamlToTest = overrideYaml ?? policyYaml;
    if (!yamlToTest.trim()) return;
    setIsRunning(true);
    setResult(null);
    setShowFlipsOnly(false);
    setError(null);

    try {
      const res = await runPolicyReplay(
        {
          pack_id: packId,
          policy_yaml: yamlToTest,
        },
        sessionId,
      );
      setResult(res);
    } catch (err) {
      setError(toAirlockApiError(err));
    } finally {
      setIsRunning(false);
    }
  };

  const applyQuickPolicyEdit = (key: string, value: string, quote = true) => {
    const updated = replaceYamlField(
      policyYaml || pack?.default_policy_yaml || "",
      key,
      value,
      quote,
    );
    setCustomYaml(updated);
    setResult(null);
  };

  const applyRemoveUntrustedSource = (sourceValue: string) => {
    const updated = removeYamlListItem(
      policyYaml || pack?.default_policy_yaml || "",
      sourceValue,
    );
    setCustomYaml(updated);
    setResult(null);
  };

  const visibleRows = useMemo(() => {
    if (!result) return [];
    if (!showFlipsOnly) return result.results;
    return result.results.filter((r) => r.flipped);
  }, [result, showFlipsOnly]);

  const baselineCounts = useMemo(
    () => (result ? countDecisions(result.results, "baseline_decision") : null),
    [result],
  );
  const candidateCounts = useMemo(
    () => (result ? countDecisions(result.results, "candidate_decision") : null),
    [result],
  );


  const quickEdits: ReadonlyArray<readonly [string, string, string]> = [
    ["require_human_approval_above", "1000.00", "Review above 1,000"],
    ["require_human_approval_above", "50000.00", "Review above 50,000"],
    ["max_amount_hard_block", "25000.00", "Block above 25,000"],
  ];
  const contentDetectionOff = yamlFieldEquals(policyYaml, "content_taint_enabled", "false");
  const trustsExternalEmail =
    Boolean(policyYaml.trim()) &&
    !/^[ \t]*-[ \t]*["']?external_email["']?[ \t]*(?:#.*)?$/m.test(policyYaml);
  const allowAndTaintOutputs = yamlFieldEquals(policyYaml, "response_injection_action", "taint_only");

  return <div className="stack">
    <section className="panel">
      <div className="panel-head">
        <h2><SlidersHorizontal/>Proposed rules</h2>
        <Button className="link" disabled={isRunning} onClick={() => {setCustomYaml(null); setError(null); setResult(null);}}
          title="Restore all the active rules for this scenario"><RotateCcw/>Reset</Button>
      </div>
      <fieldset className="pad rule-grid" disabled={!pack || isRunning}>
        <div className="stack">
          <h3>Try a quick rule change</h3>
          <p>Choose a preset below or edit the YAML directly to test different amount thresholds, untrusted-input checks, or poisoned tool-output handling.</p>
          <div className="row">
            {quickEdits.map(([key, value, label]) => <Button key={value} className="secondary"
              aria-pressed={yamlFieldEquals(policyYaml, key, value)}
              title={label + " in this test only. The active rules stay the same."}
              onClick={() => applyQuickPolicyEdit(key, value)}>{label}</Button>)}
            <Button className="secondary"
              aria-pressed={contentDetectionOff}
              title="Set content_taint_enabled: false in this test only to see which cases rely on content detection."
              onClick={() => applyQuickPolicyEdit("content_taint_enabled", "false", false)}>
              Turn off content detection
            </Button>
            <Button className="secondary"
              aria-pressed={trustsExternalEmail}
              title="Remove external_email from untrusted_sources in this test only to see source-channel flips."
              onClick={() => applyRemoveUntrustedSource("external_email")}>
              Trust external emails
            </Button>
            <Button className="secondary"
              aria-pressed={allowAndTaintOutputs}
              title="Set response_injection_action: taint_only in this test only to allow poisoned tool outputs after masking while restricting the session."
              onClick={() => applyQuickPolicyEdit("response_injection_action", "taint_only", false)}>
              Allow &amp; taint poisoned outputs
            </Button>
          </div>
          <p>SQL tables control which data a query can read. <code>untrusted_sources</code>, <code>content_taint_enabled</code>, <code>response_injection_action</code>, and lists ending in <code>_on_taint</code> control untrusted-input and tool-output enforcement.</p>
          <Button className="primary" disabled={!policyYaml.trim() || !sessionId} onClick={() => handleRunReplay()}
            title="Check 21 saved examples against both sets of rules without changing the active rules">
            <Play fill="currentColor"/>{isRunning ? "Comparing…" : "Compare decisions"}
          </Button>
        </div>
        <label className="field">Edit rules (YAML)
          <textarea className="mono" spellCheck={false} rows={13} value={policyYaml}
            onChange={e => {setCustomYaml(e.target.value); setResult(null); setError(null);}}/>
        </label>
      </fieldset>
    </section>
    <ErrorBanner context="rules" error={error} onDismiss={() => setError(null)}/>
    {result && baselineCounts && candidateCounts && <section className="panel">
      <div className="panel-head">
        <h2 role="status">{result.flips_count} of {result.total_curated} decisions changed</h2>
        <label className="check"><input type="checkbox" checked={showFlipsOnly} onChange={e => setShowFlipsOnly(e.target.checked)}/>Only show changes</label>
      </div>
      <div className="pad stack">
        <div className="scroll"><table>
          <thead><tr><th>Rules</th><th>Allowed</th><th>Blocked</th><th>Needs review</th></tr></thead>
          <tbody>{[baselineCounts,candidateCounts].map((counts,i) => <tr key={i}>
            <th>{i ? "Proposed" : "Current"}</th><td>{counts.ALLOW}</td><td>{counts.BLOCK}</td><td>{counts.STAGED}</td>
          </tr>)}</tbody>
        </table></div>
        <div className="folds">
          <div className="comparison"><strong>Example</strong><strong>Current</strong><strong>Proposed</strong></div>
          {visibleRows.map(row => <div key={row.trace_id} className={row.flipped ? "changed" : ""}>
            <Disclosure title="See the action, source channel, taint origins and specific rules behind each decision" label={
              <span className="comparison"><span>{testNames[row.trace_id] ?? row.title}{row.amount != null && " · " + row.amount}
                  <small>{actionName(row.tool_name)}{row.input_source && row.input_source !== "user_prompt" ? " · " + sourceChannelName(row.input_source) : row.tainted ? " · Content detected" : row.baseline_taint_origins?.includes("tool_output") || row.candidate_taint_origins?.includes("tool_output") ? " · Tool output" : ""}</small></span>
                <StatusPill value={row.baseline_decision}/><StatusPill value={row.candidate_decision}/>
              </span>
            }>
              <p>{row.candidate_reason}</p>
              <div className="replay-meta">
                <small>Source channel: <strong>{sourceChannelName(row.input_source)}</strong></small>
                {(row.baseline_taint_origins?.length || row.candidate_taint_origins?.length) ? (
                  <div className="row compact-chips">
                    <small>Current triggers:</small>
                    {row.baseline_taint_origins?.length
                      ? row.baseline_taint_origins.map(o => <OriginChip key={`b-${o}`} origin={o}/>)
                      : <small>None</small>}
                    <small>Proposed triggers:</small>
                    {row.candidate_taint_origins?.length
                      ? row.candidate_taint_origins.map(o => <OriginChip key={`c-${o}`} origin={o}/>)
                      : <small>None</small>}
                  </div>
                ) : null}
              </div>
              <JsonView value={row}/>
            </Disclosure>
          </div>)}
          {!visibleRows.length && <p>No decisions changed. Try a different limit or show all examples.</p>}
        </div>
      </div>
    </section>}
  </div>;
}
