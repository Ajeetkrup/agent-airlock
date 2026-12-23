import { Ban, Check, Clock3, ShieldAlert } from "lucide-react";

const labels: Record<string, string> = {
  ALLOW: "Allowed", BLOCK: "Blocked", STAGED: "Needs review", PENDING: "Pending",
  APPROVED: "Approved", REJECTED: "Rejected", EXECUTED: "Executed", VAULT_EXPIRED: "Session expired",
  TAINTED_SOURCE: "Untrusted source",
};

export function StatusPill({ value }: { value: string }) {
  const good = ["ALLOW", "APPROVED", "EXECUTED"].includes(value);
  const wait = ["PENDING", "STAGED"].includes(value);
  const Icon = good ? Check : wait ? Clock3 : value === "TAINTED_SOURCE" ? ShieldAlert : Ban;
  return <span className={"status " + (good ? "good" : wait ? "wait" : "bad")} title={value}>
    <Icon size={14}/>{labels[value] ?? value}
  </span>;
}

export function DetectorBadge({ detector }: { detector: string }) {
  const label = /deterministic_injection|injection_rule/i.test(detector)
    ? "Injection rules"
    : /prompt|injection/i.test(detector)
      ? "Injection guard"
      : /onnx|ner/i.test(detector)
        ? "Name detector"
        : "Pattern check";
  return <span title={detector}>{label}</span>;
}
