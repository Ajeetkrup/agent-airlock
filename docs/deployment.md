# AgentAirlock Deployment Guide

Choose one of two layouts. Both use a single backend worker because vault sessions are local to the process.

- **Separate UI and API**. Build the playground under `apps/playground` and run the [backend container](../backend/Dockerfile) with persistent storage at `/data` or a private PostgreSQL connection.
- **One container**. From the repository root, run `docker build -f Dockerfile.vercel -t agent-airlock .` and then `docker run --rm -p 127.0.0.1:8000:8000 -e TRUSTED_PROXY_HEADER= agent-airlock`. Open [the playground](http://127.0.0.1:8000/). This [image](../Dockerfile.vercel) builds the UI with `NEXT_PUBLIC_BACKEND_URL=same-origin` and serves it through `STATIC_UI_DIR=/app/static`. Its default SQLite file is `/tmp/airlock.db`, which disappears when the container is removed.

### Before sharing a demo

Use synthetic data. Put the API and playground behind access controls. The queue and audit read routes have no per-user authentication. A shared token authorizes decisions without verifying reviewer identity or preventing self-approval.

Set `REVIEWER_TOKEN` and any `DATABASE_URL` through private runtime configuration. Leave the reviewer token unset to disable decisions. Generate a fresh value for each environment, especially if a previous demo used a published sample token. Never put credentials in build arguments, client settings, logs or screenshots. Only trust forwarded headers when your proxy controls them and clients cannot bypass it.

The hosting examples below are configuration sketches. Confirm resource limits, pricing and access controls for the target environment before deploying.

---

## 1. Static Frontend Deployment (`apps/playground/`)

`apps/playground/next.config.ts` enables full static export (`output: "export"`, `images: { unoptimized: true }`) with zero Next.js API routes or Server Actions. All REST and SSE traffic flows directly from the browser to `NEXT_PUBLIC_BACKEND_URL`.

> **CORS requirement:** After deploying the frontend, add its exact origin (for example `https://playground.example.com`) to the backend's `ALLOWED_ORIGINS` environment variable.

### Local AI in the browser

Serve the UI on HTTPS or localhost. The static output includes the WebAssembly runtime. The model files are downloaded directly from the publisher when a visitor chooses **Download**. Keep the UI and backend on matching versions so that `POST /v1/airlock/local-input` is available. No model files or provider credentials need to be installed on the server for this mode.

The development server, `public/_headers` for Netlify and Cloudflare Pages, and `vercel.json` for Vercel configure these response headers to enable multiple CPU threads. Other static hosts can set them on the playground as well.

```http
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

Serve `.wasm` files as `application/wasm`. Without cross-origin isolation the runtime uses a single CPU thread. If you set a content security policy, ensure it permits the browser to load the local WebAssembly runtime and its blob worker, connect to your backend, and fetch the pinned model files from Hugging Face and its download redirects.

### Local Static Build Check (Windows PowerShell)

Run from the repository root (`agent-airlock`):

```powershell
Set-Location apps\playground
$env:NEXT_PUBLIC_BACKEND_URL = "https://your-backend-host.example.com"
npm.cmd ci
npm.cmd run lint
npm.cmd run build
Test-Path .\out\index.html
```

### Option A: Vercel Free

1. Import the repository in Vercel and set **Root Directory** to `apps/playground`.
2. Set **Framework Preset** to `Next.js` (or `Other` for pure static export).
3. Configure build settings:
   - **Build Command:** `npm run build` (Windows local equivalent: `npm.cmd run build`)
   - **Output Directory:** `out`
4. Add environment variable:
   - `NEXT_PUBLIC_BACKEND_URL=https://<your-backend-url>`
5. Deploy. Vercel serves `apps/playground/out/` directly from its global CDN.

### Option B: Netlify Free

1. Connect the repository in Netlify.
2. Configure build settings (note: Netlify resolves Publish directory relative to Base directory):
   - **Base directory:** `apps/playground`
   - **Build command:** `npm run build`
   - **Publish directory:** `out`
3. Add environment variable:
   - `NEXT_PUBLIC_BACKEND_URL=https://<your-backend-url>`
4. Deploy.

### Option C: Cloudflare Pages Free

1. Create a new Pages project connected to the repository.
2. Configure build settings:
   - **Root directory:** `apps/playground`
   - **Build command:** `npm run build`
   - **Build output directory:** `out`
3. Add environment variable:
   - `NEXT_PUBLIC_BACKEND_URL=https://<your-backend-url>`
4. Deploy.

---

## 2. Docker Backend Deployment (`backend/Dockerfile`)

The image runs as the non-root user `airlock` (UID 10001). The build downloads and verifies both ONNX models. Mount writable storage at `/data` to persist the SQLite database. The example passes through `REVIEWER_TOKEN` only if it exists in your shell environment.

### Build and run locally

Run from the repository root (`agent-airlock`):

```powershell
Set-Location backend
docker build -t agent-airlock-backend:latest .
docker run --rm -p 127.0.0.1:8000:8000 `
  -e ENABLED_MODULES=airlock `
  -e REVIEWER_TOKEN `
  -e ALLOWED_ORIGINS=http://localhost:3000,http://127.0.0.1:3000 `
  -v airlock_data:/data `
  agent-airlock-backend:latest
```

---

### Option A: Hugging Face Docker Spaces (16 GB RAM Free Tier)

Hugging Face Docker Spaces offers 2 vCPU and 16 GB RAM on the free CPU Basic tier, giving generous headroom for local INT8 ONNX NER and PDF redaction.

1. Create a new Space with SDK **Docker** (`Blank`).
2. Add a Space `README.md` YAML frontmatter specifying port `8000` so Spaces routes directly to uvicorn:
   ```yaml
   ---
   title: AgentAirlock Backend
   sdk: docker
   app_port: 8000
   ---
   ```
3. Push `backend/` contents (including `Dockerfile`, `.dockerignore`, `pyproject.toml`, `uv.lock`, `main.py`, `core/`, `modules/`, `scripts/`) to the Space repo.
4. Set Space **Variables & Secrets**:
   - Secret `REVIEWER_TOKEN`: strong random reviewer token
   - Variable `ALLOWED_ORIGINS`: `https://<your-frontend-domain>`
   - Variable `ENABLE_ONNX_NER`: `true`
   - Variable `TRUSTED_PROXY_HEADER`: `X-Forwarded-For`
   - Variable `TRUSTED_PROXY_HOPS`: `1`
   - Optional Secret `DATABASE_URL`: Neon PostgreSQL URL if you want persistence across Space rebuilds (otherwise `/data/airlock.db` uses SQLite WAL on container storage).
5. **Arbitrary UID compatibility:** Hugging Face Docker Spaces overrides the container UID to `1000` at runtime. Because `backend/Dockerfile` sets `chmod 1777 /data` (sticky world-writable) and `PYTHONDONTWRITEBYTECODE=1` while keeping `/app` and `/models/ner` world-readable (`a+rX`), UID `1000` can write `/data/airlock.db` (`WAL`/`SHM`) directly with PID 1 `uvicorn --workers 1` and zero entrypoint wrapper.
6. Verify `https://<user>-<space>.hf.space/ready` returns HTTP `200` with both `onnx_ner` and `onnx_injection` set to `loaded`.

---

### Option B: Google Cloud Run (1 GB RAM Free Tier) + Neon Postgres Free

Because Cloud Run instances are ephemeral and may restart, pair Cloud Run with a free-tier **Neon PostgreSQL** database (`DATABASE_URL=postgresql://...`). AgentAirlock automatically switches to PostgreSQL dialect and serializes hash-chained audit writes using `pg_advisory_xact_lock(hashtext('audit_events_chain'))`.

1. Provision a free PostgreSQL database on [Neon](https://neon.tech) and copy the `postgresql://...?sslmode=require` connection string.
2. Build and push the container image to Artifact Registry:
   ```powershell
   gcloud builds submit backend --tag gcr.io/<PROJECT_ID>/agent-airlock-backend
   ```
3. Use an authenticated proxy for browser access to this private service. Deploy to Cloud Run with `1Gi` RAM and `--workers 1` (already configured in `Dockerfile`):
   ```powershell
   gcloud run deploy agent-airlock-backend `
     --image gcr.io/<PROJECT_ID>/agent-airlock-backend `
     --region us-central1 `
     --platform managed `
     --no-allow-unauthenticated `
     --port 8000 `
     --memory 1Gi `
     --cpu 1 `
     --concurrency 20 `
     --min-instances 0 `
     --max-instances 1 `
     --set-env-vars "ENABLED_MODULES=airlock,ENABLE_ONNX_NER=true,ONNX_MODEL_DIR=/models/ner,TRUSTED_PROXY_HEADER=X-Forwarded-For,TRUSTED_PROXY_HOPS=1,ALLOWED_ORIGINS=https://<your-frontend-domain>" `
     --set-secrets "DATABASE_URL=airlock-db-url:latest,REVIEWER_TOKEN=airlock-reviewer-token:latest"
   ```
   > **Note on `max-instances=1`:** Keeping `max-instances=1` preserves single-instance RAM `PII Vault` session affinity for interactive 2PC approval demos while PostgreSQL guarantees durable audit chains and queue state.

---

### Option C: Fly.io (`1 GB` RAM)

Fly.io runs Docker containers on Firecracker microVMs with attached persistent volumes (for SQLite WAL) or external Postgres.

1. Create `backend/fly.toml`:
   ```toml
   app = "agent-airlock-backend"
   primary_region = "iad"

   [build]
     dockerfile = "Dockerfile"

   [http_service]
     internal_port = 8000
     force_https = true
     auto_stop_machines = "stop"
     auto_start_machines = true
     min_machines_running = 0

   [[vm]]
     memory = "1gb"
     cpu_kind = "shared"
     cpus = 1

   [mounts]
     source = "airlock_data"
     destination = "/data"
   ```
2. Configure the optional reviewer token in private runtime settings and deploy from `backend/`.
   ```powershell
   Set-Location backend
   fly volumes create airlock_data --size 1 --region iad
   fly secrets set ALLOWED_ORIGINS="https://<your-frontend-domain>" TRUSTED_PROXY_HEADER="Fly-Client-IP"
   fly deploy
   ```
   > **Mounted volume permissions vs. Neon Postgres:** Newly created Fly.io volumes default to `root:root` (`0755`), which is not writable by non-root `USER airlock` (UID `10001`). Either initialize the mounted volume ownership once (`chown 10001:10001 /data` or `chmod 1777 /data` via a one-off admin command), or omit `[mounts]` and set `DATABASE_URL` to a free-tier Neon PostgreSQL database for zero-volume stateless operation.

---

### Option D: Railway (`1 GB` RAM)

Railway deploys directly from `backend/Dockerfile` with `>= 1 GB` RAM containers and either a Railway Volume (`/data`) or managed PostgreSQL.

1. Create a new Railway service connected to the repository and set **Root Directory** to `backend`.
2. Railway automatically detects `backend/Dockerfile` and `backend/.dockerignore`.
3. Configure service resources to at least **1 GB RAM** and attach either:
   - A Railway PostgreSQL plugin or Neon PostgreSQL (`DATABASE_URL=postgresql://...`) — **recommended** because it avoids container volume UID configuration completely, or
   - A persistent Volume mounted at `/data` (using `SQLITE_PATH=/data/airlock.db`; note Railway mounts empty volumes as `root:root` unless configured, so ensure `/data` is owned by UID `10001` or `chmod 1777` if using SQLite WAL on a Railway volume).
4. Add service variables:
   - `ENABLED_MODULES=airlock`
   - `ENABLE_ONNX_NER=true`
   - `ONNX_MODEL_DIR=/models/ner`
   - `ALLOWED_ORIGINS=https://<your-frontend-domain>`
   - `TRUSTED_PROXY_HEADER=X-Forwarded-For`
   - `TRUSTED_PROXY_HOPS=1`
   - `REVIEWER_TOKEN=<strong-secret>`
5. Expose port `8000` via Railway's public domain and verify `/ready`.

---

### Option E: Oracle Cloud Always Free VM (Ampere A1 ARM) + SQLite WAL

Oracle Cloud Always Free **Ampere A1 ARM** (`VM.Standard.A1.Flex`, up to 4 OCPUs and 24 GB RAM free) provides generous RAM and persistent block storage ideal for zero-dependency SQLite WAL mode alongside local INT8 ONNX NER.

1. Provision a `VM.Standard.A1.Flex` instance (for example, 2 OCPUs / 12 GB RAM, Ubuntu 24.04 ARM64) and install Docker Engine + Caddy (for automatic HTTPS).
2. Create a persistent host data directory owned by UID/GID `10001`:
   ```bash
   sudo mkdir -p /var/lib/agent-airlock/data
   sudo chown -R 10001:10001 /var/lib/agent-airlock/data
   ```
3. Build and run the container bound to localhost (behind Caddy TLS):
   ```bash
   docker build -t agent-airlock-backend:latest ./backend
   docker run -d --name agent-airlock --restart unless-stopped \
     -m 2g \
     -p 127.0.0.1:8000:8000 \
     -v /var/lib/agent-airlock/data:/data \
     -e ENABLED_MODULES=airlock \
     -e SQLITE_PATH=/data/airlock.db \
     -e ENABLE_ONNX_NER=true \
     -e ONNX_MODEL_DIR=/models/ner \
     -e TRUSTED_PROXY_HEADER=X-Forwarded-For \
     -e TRUSTED_PROXY_HOPS=1 \
     -e ALLOWED_ORIGINS=https://your-frontend.example.com \
     -e REVIEWER_TOKEN \
     agent-airlock-backend:latest
   ```
4. Proxy HTTPS traffic with Caddy (`/etc/caddy/Caddyfile`):
   ```caddy
   api.your-domain.example.com {
       reverse_proxy 127.0.0.1:8000
   }
   ```
   Caddy appends the real client IP as the **rightmost** hop of `X-Forwarded-For`. Because `EdgeMiddleware` resolves `X-Forwarded-For` from the **rightmost** trusted hop (`hops[-TRUSTED_PROXY_HOPS]`, defaulting to `1`), spoofed leftmost client headers cannot bypass per-IP rate limiting.

---

## 3. Environment Variable Reference

These are application defaults. The optional [environment template](../.env.example) uses lower rate limits. The combined image overrides the SQLite path, proxy header and static UI directory.

| Variable | Default | Scope | Description |
| --- | --- | --- | --- |
| `ENABLED_MODULES` | `airlock` | Backend | Comma-separated allowlist of enabled modules (`airlock`, `cascade`, `spanbridge`, `replay`). Unknown names fail startup immediately with `ValueError`. |
| `SQLITE_PATH` | `./data/airlock.db` (`/data/airlock.db` in Docker) | Backend | File path for SQLite WAL database. Used whenever `DATABASE_URL` is unset. |
| `DATABASE_URL` | *(empty)* | Backend | Optional PostgreSQL connection string (`postgresql://...`). When set, switches persistence to `psycopg_pool` + `pg_advisory_xact_lock`. |
| `ALLOWED_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Backend | Comma-separated CORS origins permitted by outermost `CORSMiddleware`. |
| `TRUSTED_PROXY_HEADER` | *(empty)* | Backend | Reverse-proxy IP header (e.g., `X-Forwarded-For`, `CF-Connecting-IP`, or `Fly-Client-IP`) used for per-IP rate limiting. For multi-hop headers such as `X-Forwarded-For`, `EdgeMiddleware` flattens all matching headers and selects the **rightmost** trusted hop (`hops[-TRUSTED_PROXY_HOPS]`) rather than the client-spoofable leftmost hop. Leave empty when directly exposed without a trusted proxy. |
| `TRUSTED_PROXY_HOPS` | `1` | Backend | Number of trusted reverse-proxy hops counting from the right of `TRUSTED_PROXY_HEADER` (clamped to the leftmost available hop if fewer hops exist). |
| `REVIEWER_TOKEN` | *(unset)* | Backend | Shared secret checked against `X-Reviewer-Token` on `POST /v1/airlock/queue/{id}/decision`. Fail-closed (`403`) if unset, missing, or mismatched. |
| `ENABLE_ONNX_NER` | `true` | Backend | Enables local INT8 ONNX PII NER detection (`Wismut/nym-pii-multilingual-small`, `true` / `false`). When `true`, `/ready` and all ingress/simulate/MCP endpoints fail closed (`503`) if ONNX weights fail to load. |
| `ONNX_MODEL_DIR` | `./models/ner` (`/models/ner` in Docker) | Backend | Directory containing `model_quantized.onnx`, `tokenizer.json`, `config.json`, `model_meta.json`, and `manifest.sha256`. |
| `ENABLE_ONNX_INJECTION` | `true` | Backend | Enables local INT8 ONNX Prompt-Injection Guard detection (`Horizon-Labs/prompt-injection-guard-small`, `true` / `false`). When `true`, `/ready` and all ingress/simulate/MCP endpoints fail closed (`503`) if weights fail to load. |
| `INJECTION_MODEL_DIR` | `./models/injection` (`/models/injection` in Docker) | Backend | Directory containing `model_quantized.onnx`, `tokenizer.json`, `config.json`, `model_meta.json`, and `manifest.sha256`. |
| `PII_VAULT_TTL_SECONDS` | `900` | Backend | Lifetime (in seconds) of RAM-only `PII Vault` sessions and session taint flags before expiry (`410 VAULT_EXPIRED`). |
| `MAX_UPLOAD_BYTES` | `10485760` | Backend | Maximum HTTP request body / PDF upload size in bytes (`10 MiB`), enforced via `Content-Length` and streaming ASGI `receive()` accounting (`413` with CORS headers, even on chunked transfers). |
| `RATE_LIMIT_CAPACITY` | `300` | Backend | Optional token-bucket burst capacity per client IP in `EdgeMiddleware`. |
| `RATE_LIMIT_REFILL_PER_SEC` | `50` | Backend | Optional token-bucket refill rate (requests/sec) per client IP in `EdgeMiddleware`. |
| `NEXT_PUBLIC_BACKEND_URL` | `http://localhost:8000` | Frontend | Public base URL of the AgentAirlock backend baked into the static Next.js export at build time. |
| `STATIC_UI_DIR` | *(unset)* | Backend | Serve a static playground directory containing `index.html` at the API origin. |
