# RepoPilot

**RepoPilot** is an AI-assisted GitHub issue investigation and verification agent for Python repositories. Given a public GitHub repository and issue URL, it:

1. **Finds** the top candidate files likely needing changes using hybrid vector + keyword retrieval.
2. **Explains** the root cause, citing exact file paths and 1-based line numbers.
3. **Proposes** a code patch and unit tests.
4. **Verifies** the patch inside an isolated Docker sandbox and reports the real test output.

> **Safety boundary:** RepoPilot never pushes commits, posts GitHub comments, or opens pull requests on its own.

---

## Demo

![RepoPilot Offline Dry-Run Demo](docs/demo.gif)

*Captured from real `--dry-run` CLI runs in this repository using `FakeEmbeddingProvider` and `InMemoryChunkStore`.*

---

## Problem

Triaging unfamiliar repositories is slow: you have to trace error symptoms to the right files, understand why the bug happens, write a minimal patch and regression test, and verify the suite safely without executing untrusted code on your host machine.

RepoPilot automates this investigation loop behind a unified provider interface (hosted OpenAI-compatible APIs or local Ollama), enforces strict sandbox and spend limits, and streams step-by-step progress through FastAPI and Streamlit.

---

## Architecture

```mermaid
flowchart TB
    User["Developer (CLI / Streamlit UI)"] -->|"Issue URL"| API["FastAPI + Bounded Job Queue (Auth + Rate Limit)"]
    API -->|"SSE Stream"| User

    subgraph Ingestion["1. Ingestion (tree-sitter + Filters)"]
        Git["Safe Git Clone (hooks disabled)"] --> Filter["Skip Binaries, Secrets & Huge Files"]
        Filter --> AST["tree-sitter Python Chunker"]
        AST --> Emb["Embedding Provider (Hosted / Ollama / Fake)"]
        Emb --> PG[("PostgreSQL + pgvector + FTS tsvector")]
    end

    subgraph Agent["2. LangGraph Agent (Max 3 Retries + Budget Guard)"]
        U["understand_issue"] --> S["search (Vector + FTS + RRF)"]
        S --> R["read_file (1-based lines)"]
        R --> P["plan (Root Cause + Citations)"]
        P --> W["write_patch (Search/Replace + Tests)"]
        W --> T["run_tests"]
        T --> V["review"]
        V -->|"Fail & retries < 3"| P
    end

    S <-->|"Hybrid Top-K"| PG
    T <-->|"Tar over stdin"| Sandbox["Isolated Docker Container (--network=none, non-root, CPU/mem/time caps)"]
    API --> Agent
    Agent -->|"Steps, Tokens, Cost, Time"| PG
```

### Key Modules

- `src/repopilot/providers/` — Unified `LLMProvider` and `EmbeddingProvider` protocols (`hosted.py`, `ollama.py`, `fake.py`, `factory.py`).
- `src/repopilot/db/` — SQLAlchemy 2 + `pgvector` + Postgres `TSVECTOR` models, `ChunkStore`, and `RunStore` (`models.py`, `repository.py`, `run_store.py`).
- `src/repopilot/ingestion/` — Hardened git cloning, binary/secret filtering, `tree-sitter-python` AST chunking, content-hash deduplication, and `repopilot-ingest` CLI.
- `src/repopilot/retrieval/` — Vector search, sanitized `OR` keyword search, Reciprocal Rank Fusion (RRF), optional LLM reranking, file aggregation, and `repopilot-retrieve` CLI.
- `src/repopilot/evaluation/` — Pre-fix commit collector (`merge_commit_sha^1`, zero PR text), IR metrics (`Recall@5`, `Recall@10`, `MRR`), multi-setup runner, and `repopilot-eval` CLI.
- `src/repopilot/sandbox/` — Safe workspace patch applier and `DockerSandboxRunner`.
- `src/repopilot/agent/` — 7-node LangGraph state machine, untrusted-data prompts, step telemetry, and USD spend cap.
- `src/repopilot/api/` & `src/repopilot/ui/` — FastAPI server (auth, rate limits, bounded job queue, SSE, `/health`, `/health/ready`) and Streamlit UI.

---

## Setup

### Prerequisites

- Python 3.11+ (tested on Python 3.12)
- [`uv`](https://docs.astral.sh/uv/)
- Docker Engine & Docker Compose v2 (required for `pgvector` and isolated sandbox test execution)

### 1. Install dependencies & configure `.env`

```bash
uv sync --dev
cp .env.example .env
```

Edit `.env` to choose `LLM_PROVIDER` and `EMBEDDING_PROVIDER` (`hosted`, `ollama`, or `fake`) and set `EMBEDDING_DIM` (`1536` for `text-embedding-3-small`, `768` for `nomic-embed-text`).

### 2. Build the sandbox image & start services (Docker Compose)

```bash
docker build -f docker/Dockerfile.sandbox -t repopilot-sandbox:latest .
docker compose up --build -d
```

- FastAPI docs: `http://localhost:8000/docs`
- Streamlit UI: `http://localhost:8501`

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for production auth, rate limiting, and sandbox runtime notes.

### 3. CLI Quickstart (Offline Dry-Run)

```bash
# Ingest a local repo without DB or API keys
uv run repopilot-ingest /path/to/local/repo --dry-run

# Retrieve top 10 candidate files for an issue
uv run repopilot-retrieve https://github.com/owner/repo/issues/123 --repo-path /path/to/local/repo --dry-run

# Run retrieval evaluation across 4 setups
uv run repopilot-eval run --dry-run --dataset data/eval/eval_cases.jsonl

# Run lint, format check, and unit tests
uv run ruff check .
uv run ruff format --check .
uv run pytest tests/unit -v
```

---

## Real Evaluation Results

We collected **30 closed GitHub issues paired with merged PRs** (`15` from `pallets/click` and `15` from `pallets/flask`) into `data/eval/eval_cases.jsonl`. For every case:

- The repository was indexed at `merge_commit_sha^1` (the exact commit **before** the fix).
- `gold_files` were `.py` files modified/renamed/deleted by the PR that existed at `merge_commit_sha^1`.
- **Zero PR text** (PR title, body, comments, or diff) was given to the model—only the issue title and body.

Measured via `uv run repopilot-eval run --dry-run --dataset data/eval/eval_cases.jsonl`:

| Setup | Cases | Recall@5 | Recall@10 | MRR | Avg Latency (ms) | Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `keyword_only` | 30 | 0.488 | 0.603 | 0.585 | 21.0 | 0 |
| `vector_only` | 30 | 0.535 | 0.622 | 0.642 | 173.7 | 5470 |
| `hybrid_rrf` | 30 | 0.516 | 0.665 | 0.617 | 191.4 | 5470 |
| `hybrid_rrf_kw_boost` | 30 | 0.453 | 0.670 | 0.620 | 187.4 | 5470 |

> **Measurement scope:** `vector_only`, `hybrid_rrf`, and `hybrid_rrf_kw_boost` above used `FakeEmbeddingProvider` (`fake-embedding`, lexical-hash vectors) and `InMemoryChunkStore`, because no `.env` hosted API key, pulled Ollama embedding model, or `pgvector` container was active in this environment. Re-run `uv run repopilot-eval run --dataset data/eval/eval_cases.jsonl` after configuring `.env` and PostgreSQL to measure live semantic embeddings.

---

## Safety Controls

- **Untrusted data boundary:** Issue descriptions, comments, and repo code are wrapped in `<untrusted_issue>` / `<untrusted_code>` delimiters with explicit data-only instructions.
- **Isolated test sandbox:** Repo tests run exclusively inside `docker/Dockerfile.sandbox` (`--network=none`, `--user=10001:10001`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, CPU/memory/PID/timeout caps, filtered tar stream over `stdin`, no host bind mounts, no `.env` secrets, and no Docker socket). If `docker` is missing, RepoPilot refuses to run repo code on the host.
- **Secret filtering & redaction:** `.env`, `*.pem`, `*.key`, `id_rsa*`, and binary blobs are skipped during ingestion, and token patterns are scrubbed from ingested text and structured JSON logs.
- **Spend & loop caps:** Maximum 3 patch/test retries per run and a configurable `MAX_RUN_COST_USD` spend cutoff.

---

## Limitations

1. **Python repositories only:** Ingestion currently chunks `.py` files via `tree-sitter-python`.
2. **Search/replace patch format:** `write_patch` uses exact search/replace snippets rather than arbitrary line-indexed diffs; complex multi-file refactors may require retries or fail patch matching.
3. **Minimal sandbox dependencies:** `docker/Dockerfile.sandbox` preinstalls `pytest` on `python:3.12-slim`; target repositories requiring system C libraries or private dependencies will fail inside `--network=none` unless a custom sandbox image is built.
4. **In-environment verification gaps:** On the build machine used during development, `docker` was not installed and no live `pgvector` database or hosted/Ollama LLM key was configured, so live Docker container execution, `PostgresChunkStore`/`PostgresRunStore` integration tests (1 skipped), and live LLM runs remain to be verified in a Docker-enabled environment.
