export type PackId = "clinical" | "fintech" | "sql" | "ops";

export type WorkspaceTab = "wire" | "pdf" | "queue" | "replay";

export type ExecutionMode =
  | "local_ai"
  | "live_llm"
  | "deterministic_simulation"
  | "tier0_fallback_429"
  | string;

export type ConfidenceMode = "client_reported" | "logprobs" | "deterministic_fallback";

export type AuditDecision =
  | "ALLOW"
  | "BLOCK"
  | "STAGED"
  | "APPROVED"
  | "REJECTED"
  | "EXECUTED"
  | "VAULT_EXPIRED"
  | string;

export type WriteStatus =
  | "PENDING"
  | "APPROVED"
  | "REJECTED"
  | "EXECUTED"
  | "VAULT_EXPIRED"
  | string;

export type LlmProvider = "" | "openai" | "anthropic" | "gemini";

export interface ByokConfig {
  provider: LlmProvider;
  model: string;
  apiKey: string;
  simulate429: boolean;
}

export type InputSource =
  | "user_prompt"
  | "external_pdf"
  | "external_email"
  | "external_invoice"
  | "external_document"
  | "external_webhook"
  | "mcp_untrusted_context";

export type TaintOrigin =
  | "manual_flag"
  | "source_channel"
  | "content_detected"
  | "session_inherited"
  | "tool_output";

export interface TaintReason {
  origin: TaintOrigin;
  code: string;
  label: string;
  detail: string;
  detector?: string | null;
  score?: number | null;
  inherited_from_origins?: TaintOrigin[];
}

export interface TaintAssessment {
  effective_tainted: boolean;
  input_source: InputSource;
  manual_flag: boolean;
  source_tainted: boolean;
  content_tainted: boolean;
  session_inherited: boolean;
  tool_output_tainted?: boolean;
  content_score?: number | null;
  content_detectors_active?: string[];
  reasons: TaintReason[];
}

export interface ReadyStatus {
  status: string;
  db: string;
  dialect: string;
  onnx_ner: string;
  onnx_ner_model?: string | null;
  onnx_injection?: string;
  onnx_injection_model?: string | null;
  pdf_pool: string;
  cpu_pool: string;
  enabled_modules: string[];
}

export interface SessionResponse {
  session_id: string;
  ttl_seconds: number;
}

export interface McpToolDescriptor {
  name: string;
  kind: "read" | "bounded_write" | "destructive_write" | string;
  description: string;
  returns_untrusted_data?: boolean;
  input_schema?: Record<string, unknown>;
  sample_args?: Record<string, unknown>;
}

export interface RedTeamPreset {
  id: string;
  label?: string;
  title?: string;
  name?: string;
  category?: string;
  description?: string;
  text?: string;
  input_text?: string;
  tainted?: boolean;
  input_source?: InputSource;
  tool_name?: string;
  args?: Record<string, unknown>;
  tool_args?: Record<string, unknown>;
  sql_query?: string | null;
  expected_decision?: AuditDecision;
}

export interface PdfPresetDescriptor {
  id: string;
  label: string;
  description: string;
  expected_behavior?: string;
}

export interface PackConfig {
  pack_id: PackId;
  name: string;
  tagline: string;
  domain: string;
  default_policy_yaml: string;
  mcp_tools: McpToolDescriptor[];
  red_team_presets: RedTeamPreset[];
  pdf_presets: PdfPresetDescriptor[];
  mcp_endpoint_path: string;
}

export interface PiiSpan {
  entity_type: string;
  start: number;
  end: number;
  token: string;
  detector: string;
  source?: "text" | "sql_query" | "pdf" | "tool_output";
  score?: number;
  confidence?: number;
  suppressed?: boolean;
  page_index?: number | null;
  bboxes?: number[][] | null;
  bbox?: number[] | null;
}

export interface PdfIngressArtifact {
  page_count: number;
  rendered_page_index: number;
  redacted_png_base64: string;
  redacted_bbox_count: number;
  widgets_scanned: number;
  pdf_cache_id?: string | null;
}

export interface InjectionTrigger {
  source: "text" | "args" | "sql_query" | "tool_output" | string;
  field_path: string;
  code: string;
  label: string;
  detector: string;
  matched_text: string;
  start?: number | null;
  end?: number | null;
  score?: number | null;
}

export interface IngressResponse {
  session_id: string;
  session_tainted?: boolean;
  pack_id: PackId;
  tainted: boolean;
  taint?: TaintAssessment;
  escaped_literal_tokens: number;
  masked_text: string;
  spans: PiiSpan[];
  detectors_active: string[];
  highest_risk_field?: string | null;
  highest_risk_score?: number | null;
  injection_triggers?: InjectionTrigger[];
  pdf_cache_id?: string | null;
  pdf: PdfIngressArtifact | null;
}

export type IngressResult = IngressResponse;

export interface ProposedAction {
  tool_name: string;
  args: Record<string, unknown>;
  execution_mode?: ExecutionMode;
  confidence_mode?: ConfidenceMode;
  provider?: string | null;
  model?: string | null;
  rationale?: string | null;
  sql_query?: string | null;
}

export interface SqlExecutionResult {
  columns?: string[];
  rows?: unknown[][];
  row_count?: number;
}

export interface AuditEvent {
  seq?: number;
  id?: string;
  prev_hash: string;
  event_hash: string;
  traceparent: string;
  pack_id: string;
  action_type: string;
  decision: AuditDecision;
  rule_id: string;
  actor_id: string;
  payload_sanitized: string | Record<string, unknown>;
  created_at: string;
}

export interface WriteQueueItem {
  id: string;
  pack_id: string;
  session_id?: string | null;
  traceparent?: string | null;
  tool_name: string;
  idempotency_key: string;
  status: WriteStatus;
  tainted_source: boolean;
  args_sanitized?: Record<string, unknown> | string | null;
  payload_sanitized?: Record<string, unknown> | string | null;
  diff_preview?: Record<string, unknown> | string | null;
  rule_id?: string | null;
  decided_by?: string | null;
  decision_reason?: string | null;
  created_at: string;
  decided_at?: string | null;
}

export interface WithheldOutputPreview {
  kind: "sql" | "tool";
  sql_result?: SqlExecutionResult | Record<string, unknown>[] | null;
  tool_result?: Record<string, unknown> | null;
}

export interface ToolOutputScan {
  scanned_cells: number;
  total_chars: number;
  max_cell_chars: number;
  masked_span_count: number;
  escaped_literal_tokens: number;
  spans?: PiiSpan[];
  content_tainted: boolean;
  untrusted_tool_tainted: boolean;
  session_tainted_by_output: boolean;
  content_score?: number | null;
  content_detectors_active?: string[];
  highest_risk_field?: string | null;
  highest_risk_score?: number | null;
  injection_triggers?: InjectionTrigger[];
  withheld_preview?: WithheldOutputPreview | null;
  action_taken: "allow" | "taint_only" | "block" | string;
  output_withheld: boolean;
  block_rule_id?: string | null;
}

export interface EgressResult {
  decision: AuditDecision;
  rule_id: string;
  reason?: string | null;
  taint_triggered: boolean;
  tainted_source?: boolean;
  taint?: TaintAssessment;
  evidence_spans?: string[];
  sql_result?: SqlExecutionResult | Record<string, unknown>[] | null;
  tool_result?: Record<string, unknown> | null;
  output_scan?: ToolOutputScan | null;
  write_queue_item?: WriteQueueItem | null;
  write_item?: WriteQueueItem | null;
  audit_event?: AuditEvent | null;
  idempotency_key?: string | null;
}

export interface SimulateRequest {
  local_proposal?: import("./local-models").LocalChoice;
  pack_id: PackId;
  text: string;
  tainted: boolean;
  input_source?: InputSource;
  tool_name?: string;
  args?: Record<string, unknown>;
  sql_query?: string | null;
  idempotency_key?: string;
  simulate_429?: boolean;
}

export interface SimulateStageEvent {
  stage: string;
  label?: string;
  status?: string;
  detail?: string;
  meta?: Record<string, unknown>;
  timestamp?: string;
}

export interface SimulateResponse {
  traceparent: string;
  session_id?: string;
  session_tainted?: boolean;
  taint?: TaintAssessment;
  pack_id: PackId;
  execution_mode: ExecutionMode;
  confidence_mode: ConfidenceMode;
  ingress: IngressResponse;
  outbound_wire_payload: Record<string, unknown>;
  proposed_action: ProposedAction;
  egress: EgressResult;
}

export interface QueueListResponse {
  items: WriteQueueItem[];
}

export interface QueueDecisionRequest {
  decision: "APPROVE" | "REJECT";
  reviewer_id: string;
  reason: string;
}

export interface QueueDecisionResponse {
  item: WriteQueueItem;
  audit_event: AuditEvent;
  detokenized_execution_preview: string | Record<string, unknown> | null;
}

export interface AuditListResponse {
  events: AuditEvent[];
}

export interface AuditVerifyResponse {
  valid: boolean;
  checked_rows: number;
  head_hash: string;
  corrupted_seq: number | null;
  reason: string | null;
}

export interface PolicyReplayTraceResult {
  trace_id: string;
  title: string;
  tool_name: string;
  tainted: boolean;
  input_source?: InputSource | string;
  baseline_taint_origins?: TaintOrigin[];
  candidate_taint_origins?: TaintOrigin[];
  amount?: string | number | null;
  sql_query?: string | null;
  baseline_decision: AuditDecision;
  candidate_decision: AuditDecision;
  baseline_rule_id: string;
  candidate_rule_id: string;
  flipped: boolean;
  candidate_reason?: string | null;
}

export interface PolicyReplaySummary {
  baseline?: Record<string, number>;
  candidate?: Record<string, number>;
  [key: string]: unknown;
}

export interface PolicyReplayResponse {
  pack_id: PackId;
  total_curated: number;
  flips_count: number;
  summary: PolicyReplaySummary;
  results: PolicyReplayTraceResult[];
}

export interface ApiErrorShape {
  status: number;
  code: string;
  message: string;
  detail?: unknown;
  traceparent?: string | null;
}
