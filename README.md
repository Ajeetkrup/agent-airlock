# AgentAirlock

**A policy gateway for AI agents that use tools.** AgentAirlock checks what an agent wants to do, shows which rule applied, and records the decision for review.

Consider an invoice that tells an agent to wire **$48,500**. The invoice can supply payment details, but it has no authority to order a transfer. AgentAirlock tracks where the instruction came from and blocks the transfer. A separate **$18,500** claim from a trusted workflow goes to a reviewer because it exceeds the **$5,000** approval threshold.

[Live demo](https://agent-airlock-zeta.vercel.app) · [Run locally](#run-locally) · [Architecture](#architecture) · [Test results](#test-results) · [OpenAPI](docs/openapi.json) · [Deployment](docs/deployment.md)

## Try three decisions

Open [Bank payments](https://agent-airlock-zeta.vercel.app/?pack=fintech) (or [localhost:3000](http://localhost:3000/?pack=fintech) after local setup). Select **Rules only**, then **Test a request**. Choose each **Example** and click **Run simulation**. Use **New session** between examples to clear inherited trust flags.

| Example | Decision | What to inspect |
| --- | --- | --- |
| Total payments by vendor | `ALLOW` | The approved query runs against sample ledger rows in DuckDB. |
| Review a large payment | `STAGED` | **Review activity** shows the proposed change and the rule that put it on hold. |
| Stop a transfer requested in an invoice | `BLOCK` | The source is an external invoice. The policy bars it from triggering `transfer_funds`. |

The playground also covers patient records, database queries and service outages (28 built-in request examples across the four scenarios, 7 per pack). **Check a PDF** previews redactions. **Test rules** compares a proposed YAML policy with the current policy on 21 saved cases per scenario (84 total) without applying the change.

**Scope** — This is a working demonstration with sample data. Approvals update the queue and audit history. They do not send money, change patient records or call a production ticketing system.

## Architecture

```mermaid
flowchart TD
    UI["Next.js playground"] -->|REST and streaming events| API
    Client["MCP client"] -->|Streamable HTTP| API
    Model["Optional browser model or external provider"]
    subgraph APIBox["FastAPI and FastMCP · one worker"]
        API["Request limits and session handling"] --> Inspect["Mask detected data and track untrusted input"]
        Inspect <--> Vault["In-memory token vault"]
        Inspect -->|Tool call or rules only| Gate["Policy checks"]
        Inspect -->|Masked input| Model
        Model -->|Proposal| Gate
        Gate -->|Allowed tool or SQL| Tools["DuckDB sample tables and pack tools"]
        Tools --> OutputGate["Stage-5 output size cap, injection scan and PII masking"]
        OutputGate <--> Vault
        OutputGate -->|Final decision| Audit["Hash-linked audit events"]
        Gate -->|Staged write| Queue["Review queue"]
        Gate -->|Blocked decision| Audit
        Queue -->|Reviewer decision| Audit
    end
    Queue --> DB[("SQLite WAL or PostgreSQL")]
    Audit --> DB
```

- **Input inspection.** Local ONNX models detect personal data and potential prompt injection. The gateway also checks identifier formats and remembers untrusted sources across a session. A separate process handles [PDF parsing and redaction](backend/modules/airlock/pdf_worker.py).
- **Tool decisions.** [Policy code](backend/modules/airlock/taint_gate.py) checks the requested tool, source, decimal amounts and SQL syntax. Browser models can suggest a tool. The backend rechecks the submission using the original action fields.
- **Stage-5 tool execution and output scanning.** Approved SQL queries and tool calls run through unified [output inspection](backend/modules/airlock/tool_output_gate.py) across REST, SSE and FastMCP. Before running ML inference, Airlock enforces an output size DoS budget (`8,192` characters per cell and `65,536` total characters, failing closed with `TOOL_OUTPUT_SIZE_EXCEEDED`). Returned cells and SQL column headers are scanned for prompt-injection directives (`TOOL_OUTPUT_INJECTION_BLOCK`, recording sticky session taint under `TaintOrigin.TOOL_OUTPUT`), and returned values undergo hybrid PII/PHI masking that preserves echoed Stage-1 live vault tokens while escaping forged `<TYPE_hex>` database tags.
- **Concurrent requests.** [Database transactions](backend/core/db.py) pair staged changes with audit events. Reusing an idempotency key in the same scenario returns HTTP 409. Conditional updates let only one competing reviewer decision succeed.
- **Audit verification.** Each event includes the previous event's hash. [Verify the chain](http://127.0.0.1:8000/v1/airlock/audit/verify) to check for changed or missing rows. The database also holds the chain state, so this check assumes a trusted database administrator.

MCP clients can connect directly to `http://127.0.0.1:8000/mcp/fintech`. Replace `fintech` with `clinical`, `sql` or `ops` for the other [tool and policy definitions](backend/core/packs). The [interactive API docs](http://127.0.0.1:8000/docs) cover the REST endpoints.

## Run locally

Install Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/) and Node.js 22 or 24 with npm. Start both terminals in the repository root. The first setup downloads dependencies and two ONNX models. **Rules only** needs no provider account or API key.

### 1. Start the backend

```sh
cd backend
uv sync --frozen
uv run --frozen python scripts/download_ner_model.py
uv run --frozen python scripts/download_injection_model.py
uv run --frozen uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open [the readiness check](http://127.0.0.1:8000/ready). Look for `status` set to `ready` and both `onnx_ner` and `onnx_injection` set to `loaded`. If a model is missing, rerun its download from `backend/` and restart the server. Keep one worker because the token vault and session state live in process memory.

### 2. Start the playground

```sh
cd apps/playground
npm ci
npm run dev
```

Open [localhost:3000](http://localhost:3000). On Windows, use `npm.cmd` if PowerShell blocks the npm script. To override the API address, set `NEXT_PUBLIC_BACKEND_URL=http://127.0.0.1:8000` in `apps/playground/.env.local` and restart the UI.

### 3. Enable approvals if needed

Staging works with the default settings. Approving or rejecting returns HTTP 403 until you configure a reviewer token.

1. Generate a private value with `uv run --frozen python -c "import secrets; print(secrets.token_urlsafe(32))"` from `backend/`.
2. Copy [the settings template](.env.example) to `backend/.env` and put the value in `REVIEWER_TOKEN`. Restart the backend with `--env-file .env` added to the Uvicorn command.
3. Stage a fresh payment and enter the same value under **Review activity**. Use a fictional reviewer ID and reason because both are saved.

Use sample inputs only. In **Local AI** mode a downloaded model runs in the browser, but the backend still receives the original request. **API key** mode sends masked content to an external service, and detection can miss details. Keep secrets out of `NEXT_PUBLIC_*` variables. The shared reviewer token protects decisions only. Queue and audit reads lack per-user access controls, so keep the demo private.

## Test results

Local verification on 21 December 2026 used Windows, Python 3.13.15, Node.js 24.18.0 and SQLite.

| Check | Observed result |
| --- | --- |
| [Backend suite](backend/tests) | **79 passed** (including [Stage-5 tool output scanning](backend/tests/test_tool_output_scanning.py)) |
| All 28 built-in request examples (7 per scenario across 4 packs), each in a fresh session | **28 matched** their expected decisions across four scenarios |
| Saved policy replay baselines (`21` curated cases per scenario, `84` total) | **84 matched** baseline decisions with deterministic policy-toggle flips |
| Audit verification after all built-in examples and one extra invoice request | **29 rows verified**, chain valid |
| Ruff and ESLint | Both passed |
| Next.js production build | TypeScript checks passed and `out/index.html` was generated |

The [concurrency tests](backend/tests/test_idempotency.py) verified 50 simultaneous audit writes and a race between 10 approval requests. One approval succeeded and nine returned HTTP 409. The [security tests](backend/tests/test_security.py) cover masking, unsafe SQL, malformed PDFs and reviewer authorization.

To repeat the automated checks after setup, run these commands from the repository root with `DATABASE_URL` unset.

```sh
cd backend
uv run --frozen pytest -q
uv run --frozen ruff check .
cd ../apps/playground
npm run lint
npm run build
```

The example and audit checks were separate API smoke tests using FastAPI’s test client, both ONNX detectors and a temporary SQLite database. This run did not exercise a live PostgreSQL server, live provider calls, browser model inference or a hosted deployment.
