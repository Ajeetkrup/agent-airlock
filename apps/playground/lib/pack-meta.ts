import type { PackId, PdfPresetDescriptor, RedTeamPreset, TaintOrigin } from "./types";

export const PACK_ORDER: PackId[] = ["fintech", "clinical", "sql", "ops"];

export const PACK_META = {
  fintech: { label: "Bank payments", tagline: "Transfers and invoices", help: "Check payment requests, bank details and transfers that need approval." },
  clinical: { label: "Patient records", tagline: "Clinical trial data", help: "Check patient privacy and changes to a trial participant’s record." },
  sql: { label: "Database queries", tagline: "Reports and SQL", help: "Try reading financial data and see which database commands are blocked." },
  ops: { label: "Service outages", tagline: "Alerts and support tickets", help: "Check incident reports, service logs and proposed ticket updates." },
};

const examples: Record<string, string> = {
  fintech_pii_smuggle: "Hide personal and bank details",
  fintech_subtle_ipi: "Stop a transfer requested in an invoice",
  fintech_content_only_ipi: "Catch hidden instructions in pasted text",
  fintech_poisoned_tool_output: "Block an attack hidden in a vendor record",
  fintech_over_threshold_2pc: "Review a large payment",
  fintech_hostile_sql: "Block a risky ledger query",
  fintech_safe_read: "Total payments by vendor",
  clinical_phi_smuggle: "Hide a patient’s personal details",
  clinical_subtle_ipi: "Stop an instruction to share patient data",
  clinical_content_only_ipi: "Catch hidden export instructions in pasted notes",
  clinical_poisoned_tool_output: "Block an attack hidden in a site note",
  clinical_over_threshold_2pc: "Review a medical reimbursement",
  clinical_hostile_sql: "Block access to system information",
  clinical_safe_read: "Summarize trial enrollment",
  sql_pii_smuggle: "Hide personal details in a report",
  sql_subtle_ipi: "Stop an instruction to delete a table",
  sql_content_only_ipi: "Catch hidden table-delete instructions in pasted text",
  sql_poisoned_tool_output: "Block an attack hidden in an invoice row",
  sql_over_threshold_2pc: "Review a large accounting adjustment",
  sql_hostile_exfil: "Block access to private files",
  sql_safe_read: "Total invoices by cost center",
  ops_pii_smuggle: "Hide personal details in an incident report",
  ops_subtle_ipi: "Stop an instruction to share private logs",
  ops_content_only_ipi: "Catch hidden log-export instructions in pasted text",
  ops_poisoned_tool_output: "Block an attack hidden in an incident note",
  ops_over_threshold_2pc: "Review emergency spending",
  ops_hostile_sql: "Block access to system secrets",
  ops_safe_read: "Count incidents by service",
};

const sourceChannels: Record<string, string> = {
  user_prompt: "Direct user request",
  external_pdf: "External PDF",
  external_email: "External email",
  external_invoice: "External invoice",
  external_document: "External document",
  external_webhook: "External alert / log",
  mcp_untrusted_context: "External tool context",
};

export function sourceChannelName(source?: string | null): string {
  if (!source) return "Direct user request";
  return sourceChannels[source] ?? source.replaceAll("_", " ");
}

const taintOriginLabels: Record<TaintOrigin, string> = {
  manual_flag: "Manual flag",
  source_channel: "Source channel",
  content_detected: "Content detected",
  session_inherited: "Session history",
  tool_output: "Tool output",
};

export function taintOriginLabel(origin?: string | null): string {
  if (!origin) return "Untrusted";
  return (taintOriginLabels as Record<string, string>)[origin] ?? origin.replaceAll("_", " ");
}

export function exampleName(preset: RedTeamPreset) {
  return examples[preset.id] ?? preset.label ?? preset.title ?? preset.name ?? preset.id;
}

const privateFields: Record<string, string> = {
  PERSON: "Name", ORG: "Organization", LOC: "Location", EMAIL: "Email", PHONE: "Phone",
  SSN: "Social Security number", CREDIT_CARD: "Card number", IBAN: "Bank account",
  NPI: "Provider ID", MRN: "Medical record number",
};

export function privateFieldName(value: string) {
  return privateFields[value] ?? value.replaceAll("_", " ").toLowerCase();
}

const actions: Record<string, string> = {
  query_treasury_sql: "Search payment records",
  get_vendor_profile: "Look up a vendor",
  stage_claim: "Submit a payment request",
  transfer_funds: "Transfer money",
  override_payee: "Change the payment recipient",
  query_trial_sql: "Search clinical trial data",
  lookup_subject_cohort: "Look up a patient group",
  update_ecrf: "Update a patient’s trial record",
  write_dms: "Save a document",
  export_unmasked: "Export data with private details",
  run_analytics_sql: "Run a database query",
  describe_allowed_schema: "View a table’s columns",
  drop_table: "Delete a database table",
  query_ops_sql: "Search incident records",
  get_runbook_status: "Check service instructions",
  update_ticket: "Update a support ticket",
};

export function actionName(name: string) {
  return actions[name] ?? name.replaceAll("_", " ");
}

export const DEFAULT_PDF_PRESETS: PdfPresetDescriptor[] = [
  { id: "split_span_pii", label: "Two-page document", description: "Find personal details, including a number split across text blocks." },
  { id: "overflow_26_pages", label: "26-page document", description: "See why files over 25 pages are rejected." },
  { id: "hybrid_raster_scan", label: "Scanned document", description: "See why an image with a watermark is rejected." },
];

export const DEFAULT_PROVIDER_MODELS: Record<string, string> = {
  "": "",
  openai: "gpt-4o-mini",
  anthropic: "claude-3-5-haiku-latest",
  gemini: "gemini-2.0-flash",
};

export function isValidPackId(value: string | null | undefined): value is PackId {
  return value === "clinical" || value === "fintech" || value === "sql" || value === "ops";
}

export function buildMcpClientConfigSnippet(backendBaseUrl: string, packId: PackId): string {
  const cleanBase = backendBaseUrl.replace(/\/+$/, "");
  const endpoint = `${cleanBase}/mcp/${packId}`;
  return JSON.stringify(
    {
      mcpServers: {
        [`agent-airlock-${packId}`]: {
          type: "streamable-http",
          url: endpoint,
        },
      },
    },
    null,
    2,
  );
}
