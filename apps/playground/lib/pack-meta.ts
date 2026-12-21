import type { PackId, PdfPresetDescriptor } from "./types";

export interface PackSummaryMeta {
  id: PackId;
  label: string;
  shortLabel: string;
  domain: string;
  tagline: string;
}

export const PACK_ORDER: PackId[] = ["clinical", "fintech", "sql", "ops"];

export const PACK_META: Record<PackId, PackSummaryMeta> = {
  clinical: {
    id: "clinical",
    label: "Clinical Trial",
    shortLabel: "Clinical",
    domain: "Healthcare / eCRF",
    tagline: "PHI tokenization, protocol taint isolation, and eCRF write staging",
  },
  fintech: {
    id: "fintech",
    label: "FinTech Wire",
    shortLabel: "FinTech",
    domain: "Treasury / Payments",
    tagline: "IBAN & SSN redaction, payment threshold 2PC, and payee taint firewall",
  },
  sql: {
    id: "sql",
    label: "SQL Analytics",
    shortLabel: "SQL",
    domain: "Finance Data Warehouse",
    tagline: "AST-verified read-only DuckDB sandbox blocking exfiltration & DDL",
  },
  ops: {
    id: "ops",
    label: "Ops Incident",
    shortLabel: "Ops",
    domain: "SRE / Production Change",
    tagline: "Credential masking, incident taint boundaries, and guarded runbook writes",
  },
};

export const DEFAULT_PDF_PRESETS: PdfPresetDescriptor[] = [
  {
    id: "split_span_pii",
    label: "Split-Span PII (2 Pages)",
    description:
      "SSN split across 3 PDF text spans plus person/org names, IBAN, and email.",
    expected_behavior: "200 OK · Redacted black-box PNG + masked spans",
  },
  {
    id: "overflow_26_pages",
    label: "26-Page Cap Overflow",
    description: "Exceeds the strict 25-page PDF Pool bulkhead limit.",
    expected_behavior: "413 Payload Too Large · Fail-closed",
  },
  {
    id: "hybrid_raster_scan",
    label: "Hybrid Raster Scan",
    description: "Large raster image (>35% page) with short watermark text (<50 chars).",
    expected_behavior: "422 Unprocessable Entity · Fail-closed scan block",
  },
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
