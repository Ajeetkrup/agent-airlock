import type {
  ApiErrorShape,
  AuditListResponse,
  AuditVerifyResponse,
  ByokConfig,
  IngressResponse,
  InputSource,
  PackConfig,
  PackId,
  PolicyReplayResponse,
  QueueDecisionRequest,
  QueueDecisionResponse,
  QueueListResponse,
  ReadyStatus,
  SessionResponse,
  SimulateRequest,
  SimulateResponse,
  SimulateStageEvent,
} from "./types";

const RAW_BACKEND_URL = process.env.NEXT_PUBLIC_BACKEND_URL;
export const BACKEND_BASE_URL = (
  RAW_BACKEND_URL === "same-origin"
    ? ""
    : (RAW_BACKEND_URL || "http://localhost:8000")
).replace(/\/+$/, "");

export function displayBackendUrl(): string {
  if (BACKEND_BASE_URL) return BACKEND_BASE_URL;
  if (typeof window !== "undefined" && window.location?.origin) {
    return window.location.origin;
  }
  return "this server";
}

export class AirlockApiError extends Error implements ApiErrorShape {
  status: number;
  code: string;
  detail?: unknown;
  traceparent?: string | null;

  constructor(shape: ApiErrorShape) {
    super(shape.message);
    this.name = "AirlockApiError";
    this.status = shape.status;
    this.code = shape.code;
    this.detail = shape.detail;
    this.traceparent = shape.traceparent ?? null;
  }
}

export function toAirlockApiError(err: unknown): AirlockApiError {
  if (err instanceof AirlockApiError) {
    return err;
  }
  if (err instanceof DOMException && err.name === "AbortError") {
    return new AirlockApiError({
      status: 0,
      code: "REQUEST_ABORTED",
      message: "Request was cancelled.",
    });
  }
  if (err instanceof TypeError) {
    return new AirlockApiError({
      status: 0,
      code: "BACKEND_UNREACHABLE",
      message: `Cannot reach AgentAirlock backend at ${displayBackendUrl()}. Confirm the FastAPI server is running and CORS allows this origin.`,
    });
  }
  return new AirlockApiError({
    status: 0,
    code: "UNKNOWN_ERROR",
    message: err instanceof Error ? err.message : "Unexpected client error.",
  });
}

function inferErrorCode(status: number, body: unknown): string {
  if (body && typeof body === "object") {
    const record = body as Record<string, unknown>;
    if (typeof record.error_code === "string" && record.error_code) {
      return record.error_code;
    }
    if (typeof record.code === "string" && record.code) {
      return record.code;
    }
    if (typeof record.error === "string" && record.error) {
      return record.error;
    }
    if (record.detail && typeof record.detail === "object") {
      const nested = record.detail as Record<string, unknown>;
      if (typeof nested.error_code === "string" && nested.error_code) {
        return nested.error_code;
      }
      if (typeof nested.code === "string" && nested.code) {
        return nested.code;
      }
      if (typeof nested.error === "string" && nested.error) {
        return nested.error;
      }
    }
    if (typeof record.detail === "string") {
      const match = record.detail.match(/^([A-Z0-9_]{4,48}):/);
      if (match) return match[1];
      if (record.detail.includes("VAULT_EXPIRED")) return "VAULT_EXPIRED";
    }
  }

  switch (status) {
    case 401:
      return "UNMINTED_SESSION";
    case 403:
      return "FORBIDDEN_REVIEWER_TOKEN";
    case 409:
      return "CONFLICT_IDEMPOTENCY";
    case 410:
      return "VAULT_EXPIRED";
    case 413:
      return "PAYLOAD_TOO_LARGE";
    case 422:
      return "UNPROCESSABLE_POLICY_OR_PDF";
    case 429:
      return "RATE_LIMITED";
    case 503:
      return "SERVICE_UNAVAILABLE";
    default:
      return `HTTP_${status}`;
  }
}

function extractErrorMessage(status: number, body: unknown, fallbackText: string): string {
  if (body && typeof body === "object") {
    const record = body as Record<string, unknown>;
    if (typeof record.message === "string" && record.message) {
      return record.message;
    }
    if (typeof record.detail === "string" && record.detail) {
      return record.detail;
    }
    if (record.detail && typeof record.detail === "object") {
      const nested = record.detail as Record<string, unknown>;
      if (typeof nested.message === "string" && nested.message) {
        return nested.message;
      }
      if (typeof nested.detail === "string" && nested.detail) {
        return nested.detail;
      }
      if (typeof nested.reason === "string" && nested.reason) {
        return nested.reason;
      }
      return JSON.stringify(nested);
    }
  }
  if (fallbackText.trim()) {
    return fallbackText.trim();
  }
  return `Backend returned HTTP ${status}`;
}

async function parseErrorResponse(res: Response): Promise<AirlockApiError> {
  const traceparent = res.headers.get("traceparent");
  const text = await res.text().catch(() => "");
  let body: unknown = null;
  if (text) {
    try {
      body = JSON.parse(text);
    } catch {
      body = null;
    }
  }
  return new AirlockApiError({
    status: res.status,
    code: inferErrorCode(res.status, body),
    message: extractErrorMessage(res.status, body, text),
    detail: body ?? text,
    traceparent,
  });
}

function buildHeaders(options?: {
  sessionId?: string | null;
  byok?: ByokConfig | null;
  reviewerToken?: string | null;
  json?: boolean;
}): Headers {
  const headers = new Headers();
  if (options?.json) {
    headers.set("Content-Type", "application/json");
  }
  if (options?.sessionId) {
    headers.set("X-Airlock-Session", options.sessionId);
  }
  if (options?.reviewerToken && options.reviewerToken.trim()) {
    headers.set("X-Reviewer-Token", options.reviewerToken.trim());
  }
  if (options?.byok) {
    const { provider, model, apiKey } = options.byok;
    if (provider) {
      headers.set("X-LLM-Provider", provider);
      if (model.trim()) {
        headers.set("X-LLM-Model", model.trim());
      }
      if (apiKey.trim()) {
        headers.set("X-LLM-Key", apiKey.trim());
      }
    }
  }
  return headers;
}

async function requestJson<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  try {
    const res = await fetch(`${BACKEND_BASE_URL}${path}`, init);
    if (!res.ok) {
      throw await parseErrorResponse(res);
    }
    return (await res.json()) as T;
  } catch (err) {
    throw toAirlockApiError(err);
  }
}

export async function fetchReadyStatus(signal?: AbortSignal): Promise<ReadyStatus> {
  return requestJson<ReadyStatus>("/ready", {
    method: "GET",
    cache: "no-store",
    signal,
  });
}

export async function mintSession(): Promise<SessionResponse> {
  return requestJson<SessionResponse>("/v1/airlock/sessions", {
    method: "POST",
    headers: buildHeaders({ json: true }),
  });
}

export async function fetchPackConfig(
  packId: PackId,
  signal?: AbortSignal,
): Promise<PackConfig> {
  return requestJson<PackConfig>(`/v1/airlock/packs/${encodeURIComponent(packId)}`, {
    method: "GET",
    cache: "no-store",
    signal,
  });
}

export async function runIngressJson(
  payload: {
    pack_id: PackId;
    text?: string;
    pdf_preset?: string;
    pdf_cache_id?: string;
    render_only?: boolean;
    page_index?: number;
    tainted?: boolean;
    input_source?: InputSource;
  },
  sessionId: string | null,
): Promise<IngressResponse> {
  return requestJson<IngressResponse>("/v1/airlock/ingress", {
    method: "POST",
    headers: buildHeaders({ sessionId, json: true }),
    body: JSON.stringify(payload),
  });
}

export async function runIngressPdfUpload(
  params: {
    file: File;
    pack_id: PackId;
    page_index: number;
    tainted: boolean;
    input_source?: InputSource;
  },
  sessionId: string | null,
): Promise<IngressResponse> {
  const form = new FormData();
  form.append("file", params.file);
  form.append("pack_id", params.pack_id);
  form.append("page_index", String(params.page_index));
  form.append("tainted", String(params.tainted));
  if (params.input_source) {
    form.append("input_source", params.input_source);
  }

  return requestJson<IngressResponse>("/v1/airlock/ingress", {
    method: "POST",
    headers: buildHeaders({ sessionId, json: false }),
    body: form,
  });
}

export async function prepareLocalInput(
  payload: SimulateRequest, sessionId: string, signal: AbortSignal,
) {
  return requestJson<import("./local-engine").MaskedRequest>("/v1/airlock/local-input", {
    method: "POST", headers: buildHeaders({ sessionId, json: true }),
    body: JSON.stringify(payload), signal, cache: "no-store",
  });
}

export async function runSimulateSync(
  payload: SimulateRequest,
  sessionId: string | null,
  byok: ByokConfig,
): Promise<SimulateResponse> {
  return requestJson<SimulateResponse>("/v1/airlock/simulate", {
    method: "POST",
    headers: buildHeaders({ sessionId, byok, json: true }),
    body: JSON.stringify(payload),
  });
}

export async function runSimulateStream(
  payload: SimulateRequest,
  options: {
    sessionId: string | null;
    byok: ByokConfig;
    onStage: (stage: SimulateStageEvent) => void;
    signal?: AbortSignal;
  },
): Promise<SimulateResponse> {
  let res: Response;
  try {
    res = await fetch(`${BACKEND_BASE_URL}/v1/airlock/simulate/stream`, {
      method: "POST",
      headers: buildHeaders({
        sessionId: options.sessionId,
        byok: options.byok,
        json: true,
      }),
      body: JSON.stringify(payload),
      signal: options.signal,
    });
  } catch (err) {
    throw toAirlockApiError(err);
  }

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  if (!res.body) {
    throw new AirlockApiError({
      status: 500,
      code: "EMPTY_SSE_STREAM",
      message: "Backend SSE stream returned an empty body.",
      traceparent: res.headers.get("traceparent"),
    });
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finalResult: SimulateResponse | null = null;
  let streamError: AirlockApiError | null = null;

  const processBlock = (rawBlock: string) => {
    const lines = rawBlock.split(/\r?\n/);
    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of lines) {
      if (!line || line.startsWith(":")) {
        continue;
      }
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }

    if (dataLines.length === 0) {
      return;
    }

    const joinedData = dataLines.join("\n");
    let parsed: unknown;
    try {
      parsed = JSON.parse(joinedData);
    } catch {
      parsed = { detail: joinedData };
    }

    if (eventName === "stage") {
      if (parsed && typeof parsed === "object") {
        options.onStage(parsed as SimulateStageEvent);
      }
    } else if (eventName === "result") {
      finalResult = parsed as SimulateResponse;
    } else if (eventName === "error") {
      const errObj = (parsed ?? {}) as Record<string, unknown>;
      const status = typeof errObj.status === "number" ? errObj.status : 500;
      streamError = new AirlockApiError({
        status,
        code: inferErrorCode(status, errObj),
        message: extractErrorMessage(status, errObj, joinedData),
        detail: errObj,
        traceparent: res.headers.get("traceparent"),
      });
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        buffer += decoder.decode();
        break;
      }
      buffer += decoder.decode(value, { stream: true });

      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() ?? "";
      for (const part of parts) {
        if (part.trim()) {
          processBlock(part);
        }
      }
    }

    if (buffer.trim()) {
      processBlock(buffer);
    }
  } catch (err) {
    throw toAirlockApiError(err);
  } finally {
    reader.releaseLock();
  }

  if (streamError) {
    throw streamError;
  }

  if (!finalResult) {
    throw new AirlockApiError({
      status: 500,
      code: "INCOMPLETE_SSE_STREAM",
      message: "SSE stream closed before emitting a final result event.",
      traceparent: res.headers.get("traceparent"),
    });
  }

  return finalResult;
}

export async function fetchWriteQueue(
  packId?: PackId,
  signal?: AbortSignal,
): Promise<QueueListResponse> {
  const query = packId ? `?pack_id=${encodeURIComponent(packId)}` : "";
  return requestJson<QueueListResponse>(`/v1/airlock/queue${query}`, {
    method: "GET",
    cache: "no-store",
    signal,
  });
}

export async function decideWriteQueueItem(
  itemId: string,
  payload: QueueDecisionRequest,
  options: {
    reviewerToken: string;
    sessionId: string | null;
  },
): Promise<QueueDecisionResponse> {
  return requestJson<QueueDecisionResponse>(
    `/v1/airlock/queue/${encodeURIComponent(itemId)}/decision`,
    {
      method: "POST",
      headers: buildHeaders({
        sessionId: options.sessionId,
        reviewerToken: options.reviewerToken,
        json: true,
      }),
      body: JSON.stringify(payload),
    },
  );
}

export async function fetchAuditEvents(
  packId?: PackId,
  limit = 50,
  signal?: AbortSignal,
): Promise<AuditListResponse> {
  const params = new URLSearchParams();
  if (packId) params.set("pack_id", packId);
  params.set("limit", String(limit));
  return requestJson<AuditListResponse>(`/v1/airlock/audit?${params.toString()}`, {
    method: "GET",
    cache: "no-store",
    signal,
  });
}

export async function verifyAuditChain(): Promise<AuditVerifyResponse> {
  return requestJson<AuditVerifyResponse>("/v1/airlock/audit/verify", {
    method: "GET",
    cache: "no-store",
  });
}

export async function runPolicyReplay(
  payload: { pack_id: PackId; policy_yaml: string },
  sessionId: string | null,
): Promise<PolicyReplayResponse> {
  return requestJson<PolicyReplayResponse>("/v1/airlock/replay", {
    method: "POST",
    headers: buildHeaders({ sessionId, json: true }),
    body: JSON.stringify(payload),
  });
}
