# MindBridge

[![CI](https://github.com/Hrishikesh-coder/Mindbridge/actions/workflows/ci.yml/badge.svg)](https://github.com/Hrishikesh-coder/Mindbridge/actions/workflows/ci.yml)

> **Important:** MindBridge is an AI-powered emotional-support companion for research and demonstration purposes. It is **not** a medical device, does not diagnose or treat any condition, and is not a substitute for professional mental health care or emergency services.  
> **If you or someone you know is in immediate danger:** in India call **112**, or **Tele MANAS** at **14416** / **1800-891-4416** (24x7, free). Outside India, visit [findahelpline.com](https://findahelpline.com).

MindBridge is a conversational emotional-support backend and web interface built with **FastAPI**, **React**, **Qdrant**, and **Neo4j**. It combines emotion-aware signal routing, multi-query semantic retrieval, session memory, streaming LLM generation over Server-Sent Events (SSE), and safety guardrails with India-first crisis helpline escalation.

## Key Features

- **Multi-Stage Conversational Pipeline:** Emotion classification, lexical distress/masking detection, semantic retrieval, prompt assembly, and post-generation safety checks.
- **Crisis Short-Circuit & Helplines:** Deterministic keyword gate that bypasses LLM generation on high-risk inputs and immediately returns verified helpline resources, plus an elevated-distress support footer.
- **Hybrid Memory Architecture:**
  - **Qdrant (Vector Store):** Semantic search over coping strategies and supportive response examples (`all-MiniLM-L6-v2` embeddings).
  - **Neo4j (Graph Store):** Episodic turn history and user emotional profiles across sessions, with automatic in-memory fallback when offline.
- **Real-Time Streaming:** Supports both standard JSON (`POST /chat`) and SSE token streaming (`POST /chat/stream`).
- **Interactive Web UI:** React + Vite chat interface with mood check-ins, breathing/grounding exercises, and local session persistence.

## Architecture

```text
POST /chat, /chat/stream
  │
  ├─ 1. Crisis Gate        Keyword match → immediate escalation with helplines (no LLM call)
  ├─ 2. Signal Analysis    Emotion classifier (distilroberta) + lexical masking/distress cues
  ├─ 3. Memory & RAG       Neo4j episode lookback + multi-query Qdrant vector retrieval
  ├─ 4. Generation         Qwen via DashScope / OpenRouter (streamed via SSE)
  ├─ 5. Output Guards      Post-generation trivia/means filter & safety check
  └─ 6. Persistence        Optional distress footer + episodic turn update
```

## Project Structure

```text
├── api_bridge.py           # FastAPI entry point (/chat, /chat/stream, /health, /seed)
├── config.py               # Centralized thresholds, model names, and helpline config
├── pipeline/               # Signal detection, RAG prep, prompt assembly, grounding, safety gate
├── memory/                 # Qdrant semantic store, Neo4j episodic/procedural graphs, chat logger
├── models/                 # LLM client (DashScope / OpenRouter / mock) & embedder wrapper
├── safety/                 # India helpline footer logic & post-generation output guard
├── scripts/                # CLI utilities (e.g. seed_knowledge.py)
├── frontend/               # React (Vite) web application
├── ui/                     # Streamlit debug interface
├── tests/                  # Unit and integration test suites
├── evals/                  # Crisis-recall, retrieval, and grounding evaluation suite
├── loadtest/               # Locust load-testing harness and benchmark runner
└── docs/                   # Helpline verification records
```

## Getting Started

### Prerequisites

- Python 3.12+
- Node.js 18+ (for the React frontend)
- Docker (optional, for persistent Qdrant and Neo4j instances)

### 1. Backend Setup

```bash
pip install -r requirements-dev.txt
cp env.example .env
```

Edit `.env` and set either `QWEN_API_KEY` (DashScope) or `OPENROUTER_API_KEY`. Without an API key, set `LLM_BACKEND=mock` for local testing.

### 2. Start Backing Services & Seed Knowledge Base (Optional)

By default, Qdrant runs in-memory (`:memory:`) and Neo4j uses an in-process mock (`NEO4J_MOCK=true`). For persistent storage:

```bash
docker compose -f docker-compose.test.yml up -d
export QDRANT_HOST=localhost NEO4J_MOCK=false NEO4J_PASSWORD=testpassword
python scripts/seed_knowledge.py --split train --limit 2000
```

### 3. Run the API & Frontend

```bash
# Terminal 1: Start FastAPI backend
uvicorn api_bridge:app --reload --port 8000

# Terminal 2: Start React frontend
cd frontend && npm install && npm run dev
```

The API will be available at `http://localhost:8000` (interactive docs at `/docs`) and the UI at `http://localhost:5173`.

## Testing, Evals & CI

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs unit tests, Qdrant/Neo4j integration tests, and evaluation regression gates on every push and pull request.

```bash
# Unit tests (uses mock LLM and in-memory stores)
python -m pytest -v

# Integration tests (requires Qdrant + Neo4j via docker-compose.test.yml)
MINDBRIDGE_INTEGRATION=1 QDRANT_HOST=localhost NEO4J_MOCK=false \
  NEO4J_PASSWORD=testpassword LLM_BACKEND=mock python -m pytest tests/integration -v

# Run evaluation suite
QDRANT_HOST=localhost python -m evals.run_all

# Run Locust load tests
python loadtest/run.py
```

## Safety & Helplines

All helpline numbers are centrally managed in `config.HELPLINES_INDIA` and verified against official sources in [`docs/HELPLINES.md`](docs/HELPLINES.md). Automated tests in `tests/test_helplines.py` ensure consistency across the crisis escalation message, elevated support footer, and React UI.

## Known Limitations

- Keyword-based crisis detection can miss indirect, coded, or non-English phrasing and should not be relied upon as a standalone safety mechanism.
- The elevated-distress footer's emotion-severity trigger is currently disabled in the HTTP path to avoid false positives on routine conversations.
- The post-generation NLI grounding guard is experimental and does not yet reliably catch all unanchored factual claims.
- Throughput under high concurrency on a single worker is constrained by synchronous model/database calls and local JSON log writes.
- Conversation logs are stored locally in JSON files when enabled.
