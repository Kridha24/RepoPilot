# RepoPilot Deployment Guide

This guide covers deploying RepoPilot safely with PostgreSQL (`pgvector`), the FastAPI backend, the Streamlit UI, and the isolated Docker test sandbox.

---

## 1. Prerequisites

- Docker Engine & Docker Compose v2
- `uv` (for local CLI tools and tests)
- Either:
  - A hosted OpenAI-compatible API key, **or**
  - A local/networked Ollama instance (`nomic-embed-text` for embeddings, `qwen2.5-coder:7b` or similar for chat)

---

## 2. Configure Environment (`.env`)

Copy `.env.example` to `.env` (never commit `.env`):

```bash
cp .env.example .env
```

Recommended production settings in `.env`:

```dotenv
# Enable API key protection on /runs endpoints
REQUIRE_AUTH=true
API_AUTH_KEY=<generate-a-long-random-secret>

# Per-client rate limiting & bounded job queue
RATE_LIMIT_REQUESTS=10
RATE_LIMIT_WINDOW_SECONDS=60
JOB_QUEUE_MAX_SIZE=32
JOB_WORKER_COUNT=2

# Per-run LLM budget guard (USD)
MAX_RUN_COST_USD=0.50

# Structured JSON logs
LOG_LEVEL=INFO
LOG_JSON=true
```

Make sure `EMBEDDING_DIM` matches your selected embedding model:
- `text-embedding-3-small`: `1536`
- `nomic-embed-text`: `768`

---

## 3. Build the Isolated Sandbox Image

RepoPilot **never** runs untrusted repository code on the host. Build the sandbox runner image first:

```bash
docker build -f docker/Dockerfile.sandbox -t repopilot-sandbox:latest .
```

The sandbox image:
- Runs as non-root `10001:10001` (`sandbox`)
- Uses `--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`
- Enforces CPU (`--cpus=1.0`), memory (`--memory=512m`), PID (`--pids-limit=128`), and execution time caps
- Receives only a filtered tar stream over `stdin` (no `.git`, no `.env`, no host mounts, no Docker socket)

> **Sandbox Runtime Topology:** In `docker-compose.yml`, the `api` service talks to an isolated `sandbox-daemon` (`docker:27-dind`) over mutual TLS (`DOCKER_HOST=tcp://sandbox-daemon:2376`, `DOCKER_TLS_VERIFY=1`, `DOCKER_CERT_PATH=/certs/client`) so test containers never share host folders, secrets, or the host Docker socket, and no unauthenticated Docker daemon port is exposed.

---

## 4. Start Services with Docker Compose

```bash
docker compose up --build -d
```

Services started:
- **PostgreSQL + pgvector**: `localhost:5432`
- **FastAPI API**: `http://localhost:8000`
- **Streamlit UI**: `http://localhost:8501`

---

## 5. Verify Health & Readiness

```bash
# Liveness
curl http://localhost:8000/health

# Readiness (checks PostgreSQL connectivity, queue capacity, and Docker availability)
curl http://localhost:8000/health/ready
```

Submit an authenticated run:

```bash
curl -X POST http://localhost:8000/runs \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_AUTH_KEY" \
  -d '{"issue_url": "https://github.com/pallets/click/issues/3362"}'
```

---

## 6. Local Development (Without Containers)

Run API and UI locally against `.env` (or in offline `fake` mode):

```bash
uv run repopilot-api
uv run streamlit run src/repopilot/ui/app.py
```
