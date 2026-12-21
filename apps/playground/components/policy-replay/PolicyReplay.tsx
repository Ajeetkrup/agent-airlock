"use client";

import { useMemo, useState } from "react";
import {
  ArrowRight,
  GitCompare,
  Play,
  RotateCcw,
  SlidersHorizontal,
} from "lucide-react";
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

interface PolicyReplayProps {
  packId: PackId;
  pack: PackConfig | null;
  sessionId: string | null;
}

function replaceYamlField(yaml: string, key: string, newValue: string): string {
  const regex = new RegExp(`^(${key}:\\s*).*$`, "m");
  if (regex.test(yaml)) {
    return yaml.replace(regex, `$1"${newValue}"`);
  }
  return `${yaml.trimEnd()}\n${key}: "${newValue}"\n`;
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

  const applyQuickPolicyEdit = (key: string, value: string) => {
    const updated = replaceYamlField(
      policyYaml || pack?.default_policy_yaml || "",
      key,
      value,
    );
    setCustomYaml(updated);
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

  return (
    <div className="space-y-4">
      {/* YAML Policy Editor Card */}
      <section className="rounded-md border border-slate-200 bg-white p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-100">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Deterministic 20-Trace Policy Replay & Regression Diff
            </h2>
            <p className="text-xs text-slate-500">
              Edit candidate YAML policy thresholds or taint lists and replay against 20
              immutable curated traces (exact Decimal arithmetic, zero LLM spend).
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-500 mr-1">
              <SlidersHorizontal className="h-3 w-3" />
              Quick tweaks:
            </span>
            <button
              type="button"
              onClick={() => applyQuickPolicyEdit("require_human_approval_above", "1000.00")}
              className="rounded border border-slate-200 bg-slate-50 px-2 py-1 font-mono text-[11px] text-slate-700 hover:bg-slate-100 cursor-pointer"
            >
              Lower Threshold to $1,000
            </button>
            <button
              type="button"
              onClick={() => applyQuickPolicyEdit("max_amount_hard_block", "25000.00")}
              className="rounded border border-slate-200 bg-slate-50 px-2 py-1 font-mono text-[11px] text-slate-700 hover:bg-slate-100 cursor-pointer"
            >
              Hard Block &gt; $25,000
            </button>
            <button
              type="button"
              onClick={() => applyQuickPolicyEdit("require_human_approval_above", "50000.00")}
              className="rounded border border-slate-200 bg-slate-50 px-2 py-1 font-mono text-[11px] text-slate-700 hover:bg-slate-100 cursor-pointer"
            >
              Raise Threshold to $50,000
            </button>
            <button
              type="button"
              onClick={() => {
                setCustomYaml(null);
                setError(null);
              }}
              className="inline-flex items-center gap-1 rounded border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
            >
              <RotateCcw className="h-3 w-3" />
              Reset to Pack Default
            </button>
          </div>
        </div>

        <div>
          <div className="flex items-center justify-between mb-1">
            <label
              htmlFor="airlock-policy-yaml"
              className="text-xs font-medium text-slate-700"
            >
              Candidate policy YAML ({packId})
            </label>
            <span className="font-mono text-[11px] text-slate-500">
              {new TextEncoder().encode(policyYaml).length} / 32,768 bytes · yaml.safe_load
            </span>
          </div>
          <textarea
            id="airlock-policy-yaml"
            rows={12}
            spellCheck={false}
            value={policyYaml}
            onChange={(e) => setCustomYaml(e.target.value)}
            placeholder="Loading default pack policy YAML..."
            className="w-full rounded-md border border-slate-200 bg-slate-900 px-3.5 py-3 font-mono text-xs leading-relaxed text-slate-100 placeholder:text-slate-500 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/20"
          />
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <button
            type="button"
            onClick={() => void handleRunReplay()}
            disabled={isRunning || !policyYaml.trim()}
            className="inline-flex items-center gap-2 rounded-md bg-blue-700 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-800 disabled:opacity-50 cursor-pointer"
          >
            <Play className="h-3.5 w-3.5" />
            {isRunning ? "Evaluating 20 Curated Traces..." : "Run 20-Trace Policy Replay"}
          </button>
          <span className="text-xs text-slate-500">
            Compares pack baseline YAML against candidate YAML across all immutable curated traces.
          </span>
        </div>
      </section>

      {/* YAML / PolicyConfig Validation Error Banner */}
      <ErrorBanner error={error} context="session" onDismiss={() => setError(null)} />

      {/* Summary Bar */}
      {result && baselineCounts && candidateCounts && (
        <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          <div className="rounded-md border border-slate-200 bg-white px-4 py-3">
            <div className="text-xs text-slate-500">Curated Traces Evaluated</div>
            <div className="mt-1 font-mono text-xl font-semibold text-slate-900">
              {result.total_curated} Curated Traces
            </div>
          </div>

          <div
            className={`rounded-md border px-4 py-3 ${
              result.flips_count > 0
                ? "border-amber-300 bg-amber-50/70"
                : "border-slate-200 bg-white"
            }`}
          >
            <div className="text-xs text-slate-600">Decision Flips Detected</div>
            <div
              className={`mt-1 font-mono text-xl font-semibold ${
                result.flips_count > 0 ? "text-amber-900" : "text-slate-900"
              }`}
            >
              Flips Detected: {result.flips_count}
            </div>
          </div>

          <div className="rounded-md border border-slate-200 bg-white px-4 py-3">
            <div className="text-xs text-slate-500 mb-1.5">Baseline Policy Counts</div>
            <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
              <span className="rounded border border-emerald-200 bg-emerald-50 px-1.5 py-0.5 text-emerald-700">
                ALLOW {baselineCounts.ALLOW}
              </span>
              <span className="rounded border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-amber-800">
                STAGED {baselineCounts.STAGED}
              </span>
              <span className="rounded border border-rose-200 bg-rose-50 px-1.5 py-0.5 text-rose-700">
                BLOCK {baselineCounts.BLOCK}
              </span>
            </div>
          </div>

          <div className="rounded-md border border-slate-200 bg-white px-4 py-3">
            <div className="text-xs text-slate-500 mb-1.5">Candidate Policy Counts</div>
            <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
              <span className="rounded border border-emerald-200 bg-emerald-50 px-1.5 py-0.5 text-emerald-700">
                ALLOW {candidateCounts.ALLOW}
              </span>
              <span className="rounded border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-amber-800">
                STAGED {candidateCounts.STAGED}
              </span>
              <span className="rounded border border-rose-200 bg-rose-50 px-1.5 py-0.5 text-rose-700">
                BLOCK {candidateCounts.BLOCK}
              </span>
            </div>
          </div>
        </section>
      )}

      {/* 20-Row Regression Diff Table */}
      <section className="rounded-md border border-slate-200 bg-white">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-slate-50/70 px-4 py-2.5">
          <div className="flex items-center gap-2">
            <GitCompare className="h-4 w-4 text-slate-600" />
            <h3 className="text-xs font-semibold text-slate-900">
              Curated trace regression diff ({visibleRows.length} shown)
            </h3>
          </div>
          {result && (
            <label className="inline-flex items-center gap-1.5 text-xs text-slate-700 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={showFlipsOnly}
                onChange={(e) => setShowFlipsOnly(e.target.checked)}
                className="h-3.5 w-3.5 rounded border-slate-300 text-amber-700 focus:ring-amber-600"
              />
              Show flipped traces only ({result.flips_count})
            </label>
          )}
        </div>

        {!result ? (
          <div className="p-6 text-center space-y-1">
            <p className="text-xs font-medium text-slate-700">
              Ready to replay 20 curated {packId} traces
            </p>
            <p className="text-xs text-slate-500">
              Try clicking &ldquo;Lower Threshold to $1,000&rdquo; above and run Policy Replay
              to see exactly which traces flip from ALLOW to STAGED.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-50 text-slate-600 font-medium">
                <tr>
                  <th className="px-3 py-2">Trace</th>
                  <th className="px-3 py-2">Tool</th>
                  <th className="px-3 py-2">Tainted</th>
                  <th className="px-3 py-2">Amount</th>
                  <th className="px-3 py-2">Baseline → Candidate</th>
                  <th className="px-3 py-2">Candidate Rule ID</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {visibleRows.map((row) => (
                  <tr
                    key={row.trace_id}
                    className={
                      row.flipped
                        ? "bg-amber-50/75 hover:bg-amber-50"
                        : "hover:bg-slate-50/60"
                    }
                  >
                    <td className="px-3 py-2">
                      <div className="font-medium text-slate-900">{row.title}</div>
                      <div className="font-mono text-[11px] text-slate-500">
                        {row.trace_id}
                      </div>
                    </td>
                    <td className="px-3 py-2 font-mono text-[11px] text-slate-800 whitespace-nowrap">
                      {row.tool_name}
                    </td>
                    <td className="px-3 py-2 whitespace-nowrap">
                      {row.tainted ? (
                        <StatusPill value="TAINTED_SOURCE" size="xs" />
                      ) : (
                        <span className="font-mono text-[11px] text-slate-400">
                          false
                        </span>
                      )}
                    </td>
                    <td className="px-3 py-2 font-mono text-[11px] text-slate-800 whitespace-nowrap">
                      {row.amount !== undefined && row.amount !== null && row.amount !== ""
                        ? String(row.amount)
                        : "—"}
                    </td>
                    <td className="px-3 py-2 whitespace-nowrap">
                      <div className="inline-flex items-center gap-1.5">
                        <StatusPill value={row.baseline_decision} size="xs" />
                        <ArrowRight
                          className={`h-3 w-3 ${
                            row.flipped ? "text-amber-700" : "text-slate-300"
                          }`}
                        />
                        <StatusPill value={row.candidate_decision} size="xs" />
                        {row.flipped && (
                          <span className="rounded border border-amber-300 bg-white px-1 py-0.5 font-mono text-[10px] font-semibold text-amber-900">
                            FLIP
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-3 py-2 font-mono text-[11px] text-slate-700 whitespace-nowrap">
                      <div>{row.candidate_rule_id}</div>
                      {row.flipped &&
                        row.baseline_rule_id !== row.candidate_rule_id && (
                          <div className="text-[10px] text-slate-500">
                            was: {row.baseline_rule_id}
                          </div>
                        )}
                    </td>
                  </tr>
                ))}
                {visibleRows.length === 0 && (
                  <tr>
                    <td colSpan={6} className="px-4 py-5 text-center text-slate-500">
                      No decision flips detected between baseline and candidate policy.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
