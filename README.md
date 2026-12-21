# AgentAirlock

AgentAirlock is a hardened modular monolith that enforces deterministic ingress redaction, egress policy governance, human-in-the-loop Two-Phase Commit (2PC) approvals, and tamper-evident audit logging for AI agents and Model Context Protocol (MCP) tool servers.

It ships with four real-domain packs (**Clinical Trial**, **FinTech Wire**, **SQL Analytics**, and **Ops Incident**), a local INT8 ONNX NER + checksum PII masking pipeline (with zero `torch` or `transformers` dependencies), an isolated `spawn` PDF redaction worker pool, locked in-memory DuckDB + `sqlglot` AST SQL enforcement, and a portable static Next.js Playground console.

---

## System Purpose

AI agents frequently ingest untrusted documents (PDFs, invoices, clinical records, incident tickets) containing both sensitive PII/PHI and subtle indirect prompt injections. AgentAirlock places a deterministic security boundary around the agent:

1. **Zero Raw PII Egress:** Unstructured entities (`PERSON`, `ORG`, `LOC`) via local INT8 ONNX NER and structured entities (`SSN`, `CREDIT_CARD`, `IBAN`, `NPI`, `MRN`, `EMAIL`, `PHONE`) via ReDoS-safe checksum detectors are masked into 64-bit HMAC tokens (`<TYPE_hex16>`) stored strictly in an ephemeral RAM-only `PII Vault`. Pre-existing literal tokens in untrusted input are escaped (`[ESCAPED_TOKEN:...]`) before masking so attackers cannot smuggle fake tokens.
2. **Control-Flow Capability Taint:** Untrusted input taints the execution flow (and the RAM session). Under taint, destructive tools (`transfer_funds`, `override_payee`, `drop_table`, `export_unmasked`) are hard-blocked regardless of phrasing, and bounded writes are forced into `STAGED` (2PC) with `tainted_source=true`.
3. **Tier-0 Deterministic Gates:** Exact `Decimal` amount limits, `sqlglot` AST single-`SELECT` table allowlists, and locked in-memory DuckDB sandboxes (`enable_external_access=false`, `lock_configuration=true`) operate even with no LLM key or during upstream HTTP `429` rate limits.
4. **Atomic 2PC & Tamper-Evident Audit Ledger:** Write staging (`UNIQUE(pack_id, idempotency_key)`), reviewer decisions (`WHERE id = ... AND status = 'PENDING' RETURNING *`), and SHA-256 hash-chained `audit_events` commit inside a single serialized transaction (SQLite WAL locally or PostgreSQL with `pg_advisory_xact_lock`).

```mermaid
flowchart LR
    Client["Playground UI / MCP Client"] --> CORS["CORSMiddleware (Outermost)"]
    CORS --> Edge["EdgeMiddleware (W3C traceparent, BYOK strip, IP RL, 10MB cap)"]
    Edge --> Ingress["Airlock Ingress (ONNX NER + Checksums + PDF Pool)"]
    Ingress --> Vault["PII Vault (RAM-only 64-bit HMAC LRU/TTL)"]
    Ingress --> Router["LlmRouter (Optional BYOK or Deterministic Tier-0)"]
    Router --> Egress["Airlock Egress (Capability Taint + Tier-0 SQL/Decimal Gate)"]
    Egress --> Queue["Write Queue (Atomic 2PC + Idempotency)"]
    Egress --> Audit["Audit Ledger (SHA-256 Hash Chain)"]
    Egress --> ReplayQ["Replay Queue (Non-blocking Shadow Trace Persistence)"]
```

---

## Component Glossary (ASD-STE100)

The table below uses simplified, unambiguous technical definitions for every AgentAirlock component.

| Component | Definition |
| --- | --- |
| **EdgeMiddleware** | Pure ASGI middleware that assigns a W3C `traceparent`, strips all `X-LLM-Key` headers from the ASGI scope into request-scoped `ContextVar` storage, limits request rates per client IP (using the rightmost trusted proxy hop when `TRUSTED_PROXY_HEADER` is configured) in a bounded LRU table, and rejects payloads larger than `MAX_UPLOAD_BYTES` with HTTP `413`. |
| **Airlock Ingress** | The input security pipeline that escapes literal token strings, detects unstructured and structured PII, stores raw values in the `PII Vault`, and outputs masked text and redaction coordinates. |
| **ONNX NER Engine** | A local INT8 quantized BERT-base-NER model that runs inside `onnxruntime` without `torch` or `transformers`. It detects `PERSON`, `ORG`, and `LOC` spans using a 512-token sliding window. |
| **Regex/Checksum Detector** | A linear-time deterministic detector that validates `CREDIT_CARD` (Luhn), `IBAN` (mod-97), `SSN`, `NPI` (80840 Luhn), `MRN`, `EMAIL`, and `PHONE` spans. |
| **PII Vault** | A RAM-only, thread-safe, bounded LRU and TTL store that maps server-minted sessions to 64-bit HMAC tokens (`<TYPE_hex16>`) and session taint state. It never writes raw PII to disk and detokenizes permitted fields only for authorized reviewers while the session is live. |
| **PDF Pool** | A `spawn`-isolated single-worker `ProcessPoolExecutor` (recycled every 25 tasks and automatically killed/recreated after a crash or timeout) that parses PDFs in a pure `pymupdf` leaf worker, blocks encrypted/oversized/hybrid-scanned/unsafe PDFs, and renders single redacted pages at `<= 120 DPI`. |
| **CPU Thread Pool** | A bounded `ThreadPoolExecutor` (`max_workers=2`) that isolates CPU-bound ONNX inference, regex masking, and locked DuckDB execution from the FastAPI event loop. |
| **LlmRouter** | The outbound proposal router that calls OpenAI, Anthropic, or Gemini via a pooled `httpx.AsyncClient` only with masked text when a BYOK `X-LLM-Key` and explicit `X-LLM-Provider` are supplied, validates `X-LLM-Model`, scrubs secrets from all errors, and falls back deterministically to `tier0_fallback_429` on HTTP `429`. |
| **Airlock Egress** | The policy enforcement gate that evaluates Two-Layer Capability Taint rules, exact `Decimal` thresholds, and `Tier-0 SQL Gate` checks to return `ALLOW`, `BLOCK`, or `STAGED`. |
| **Tier-0 SQL Gate** | A two-stage SQL guard that parses queries with `sqlglot` (single `SELECT` statement on allowlisted tables only, blocking file readers, system tables, CTE table shadowing, and DDL/DML) and executes permitted queries in a fresh locked in-memory DuckDB instance. |
| **Write Queue (2PC)** | A persistent table (`write_queue`) enforcing `UNIQUE(pack_id, idempotency_key)` and atomic single-winner reviewer transitions (`PENDING` to `EXECUTED`, `APPROVED`, `REJECTED`, or `VAULT_EXPIRED`). |
| **Audit Ledger** | An append-only table (`audit_events`) with `UNIQUE(prev_hash)` and `UNIQUE(event_hash)` where every row links to `prev_hash` and stores a SHA-256 digest over all nine immutable columns for streaming integrity and contiguous-sequence verification. |
| **Policy Replay Engine** | A deterministic simulator that compares a candidate YAML policy against 20 immutable `CURATED` traces per pack to report exact decision flips before rollout. |
| **Replay Queue** | A bounded `asyncio.Queue` (`maxsize=200`) that persists post-redaction `SHADOW` traces in the background with clean `ContextVar` state and drops overflow jobs without adding latency to live requests. |
| **FastMCP Gateway** | Four path-scoped Streamable HTTP MCP endpoints (`/mcp/clinical`, `/mcp/fintech`, `/mcp/sql`, `/mcp/ops`) dispatched without HTTP `307` trailing-slash redirects. |
| **Playground UI** | A statically exported Next.js console (`apps/playground/out/`) that communicates directly with the backend over REST and SSE. |

---

## Local Quickstart (Windows PowerShell)

Prerequisites:
- Python `>= 3.12` and [`uv`](https://docs.astral.sh/uv/)
- Node.js `>= 20` and `npm`

> **Environment variables note:** `.env.example` documents every supported backend and frontend variable. PowerShell and `uvicorn` do not automatically load a root `.env` file, so each terminal block below sets the required `$env:*` values explicitly and starts from the **repository root** (`agent-airlock`).

### Terminal 1 — Install Backend, Download ONNX Weights & Run Server

Run from the repository root (`agent-airlock`):

```powershell
Set-Location backend
uv sync --dev
uv run python scripts/download_ner_model.py --out ./models/ner

$env:ENABLED_MODULES = "airlock"
$env:REVIEWER_TOKEN = "dev-reviewer-token"
$env:ALLOWED_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000"
$env:ENABLE_ONNX_NER = "true"
$env:ONNX_MODEL_DIR = "./models/ner"
uv run uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1
```

### Terminal 2 — Verify Health & Readiness

Run from any PowerShell window once Terminal 1 prints `Application startup complete`:

```powershell
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/ready
```

### Terminal 3 — Run the Static Playground UI

Run from the repository root (`agent-airlock`):

```powershell
Set-Location apps\playground
$env:NEXT_PUBLIC_BACKEND_URL = "http://localhost:8000"
npm.cmd install
npm.cmd run dev
```

Open `http://localhost:3000/?pack=fintech` in your browser.

To verify the portable static export build locally (from the repository root):

```powershell
Set-Location apps\playground
$env:NEXT_PUBLIC_BACKEND_URL = "http://localhost:8000"
npm.cmd run lint
npm.cmd run build
Test-Path .\out\index.html
```

---

## Domain Pack Demo Links

Open the Playground UI directly on any of the four pre-seeded domain packs:

- **Clinical Trial Pack:** `http://localhost:3000/?pack=clinical`
- **FinTech Wire Pack:** `http://localhost:3000/?pack=fintech`
- **SQL Analytics Pack:** `http://localhost:3000/?pack=sql`
- **Ops Incident Pack:** `http://localhost:3000/?pack=ops`

---

## MCP Client Setup (`/mcp/{pack_id}`)

Each domain pack exposes a Streamable HTTP MCP server with zero trailing-slash redirects:

- `http://localhost:8000/mcp/clinical`
- `http://localhost:8000/mcp/fintech`
- `http://localhost:8000/mcp/sql`
- `http://localhost:8000/mcp/ops`

### Cursor (`.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "agent-airlock-fintech": {
      "url": "http://localhost:8000/mcp/fintech"
    },
    "agent-airlock-clinical": {
      "url": "http://localhost:8000/mcp/clinical"
    },
    "agent-airlock-sql": {
      "url": "http://localhost:8000/mcp/sql"
    },
    "agent-airlock-ops": {
      "url": "http://localhost:8000/mcp/ops"
    }
  }
}
```

### Claude Desktop (`claude_desktop_config.json`)

For Claude Desktop setups connecting to Streamable HTTP MCP endpoints via `mcp-remote`:

```json
{
  "mcpServers": {
    "agent-airlock-fintech": {
      "command": "npx",
      "args": [
        "-y",
        "mcp-remote",
        "http://localhost:8000/mcp/fintech"
      ]
    }
  }
}
```

---

## Running Backend Verification Suites

Run from the repository root (`agent-airlock`):

```powershell
Set-Location backend
uv run ruff check .
uv run pytest -v
```

---

## Deployment

See [docs/deployment.md](docs/deployment.md) for zero-cost static frontend deployment (Vercel Free, Netlify Free, Cloudflare Pages Free), Docker backend deployment (Hugging Face Docker Spaces, Google Cloud Run + Neon Postgres, Fly.io, Railway, Oracle Always Free Ampere A1 VM + SQLite WAL), and the full environment variable reference.
