# MindBridge

[![CI](https://github.com/Hrishikesh-coder/Mindbridge/actions/workflows/ci.yml/badge.svg)](https://github.com/Hrishikesh-coder/Mindbridge/actions/workflows/ci.yml)

> **⚠️ Not a clinical product.** MindBridge is a research and portfolio project. It is not a medical
> device, it does not diagnose or treat anything, and it is not a substitute for a doctor, therapist
> or crisis service. Its crisis detection is known to miss many high-risk messages (see
> [Evaluation](#evaluation)). **If you or someone you know is in danger, contact emergency services
> now:** in India call **112**, or **Tele MANAS 14416 / 1800-891-4416** (24x7, free). Outside India,
> see [findahelpline.com](https://findahelpline.com).

MindBridge is an emotional-support chat backend: a FastAPI service that combines emotion detection,
retrieval from a vector store (Qdrant), conversational memory in a graph database (Neo4j), LLM
generation streamed over SSE, and safety checks with India-specific helpline escalation.

## Architecture

```
POST /chat, /chat/stream
  │
  ├─ 1. Crisis gate: keyword match → fixed escalation message with helplines (no LLM call)
  ├─ 2. Signals: emotion classifier (distilroberta) + lexical masking/distress cues
  ├─ 3. Memory: Neo4j episode summaries + multi-query Qdrant retrieval (MiniLM embeddings)
  ├─ 4. Generation: Qwen via DashScope/OpenRouter, streamed as SSE
  ├─ 5. Output guards: means/trivia filter, post-generation safety check
  └─ 6. Elevated-distress footer with helplines; episodic turn written to Neo4j
```

If Qdrant or Neo4j is unreachable, that store's step is skipped (null-object fallback) and the
turn still completes without that context. The integration tests check this against stopped ports.

| Path | Contents |
|---|---|
| `api_bridge.py` | FastAPI entry point (`/chat`, `/chat/stream`, `/health`, `/seed`) |
| `pipeline/` | Signals, retrieval, prompt building, grounding guard, safety gate |
| `memory/` | Qdrant semantic store, Neo4j episodic and procedural graphs |
| `safety/` | Helpline footer logic, output guard |
| `frontend/` | React (Vite) chat UI |
| `tests/` | Unit tests; `tests/integration/` runs against real Qdrant + Neo4j |
| `evals/` | Crisis-recall, retrieval and grounding evals with a CI regression gate |
| `loadtest/` | Locust load test and reproducible benchmark runner |

## Getting started

```bash
pip install -r requirements-dev.txt
cp env.example .env                          # add QWEN_API_KEY or OPENROUTER_API_KEY; without one the LLM is mocked
docker compose -f docker-compose.test.yml up -d
export QDRANT_HOST=localhost NEO4J_MOCK=false NEO4J_PASSWORD=testpassword
python seed_knowledge.py --split train --limit 2000
uvicorn api_bridge:app --port 8000
cd frontend && npm install && npm run dev
```

## Testing and CI

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs three jobs on every push and PR:

| Job | What it runs |
|---|---|
| **Unit tests** | `pytest` with the LLM stubbed and in-process stores |
| **Integration tests** | `tests/integration` against **real Qdrant v1.20 and Neo4j 5.26 service containers**: seeding and retrieval, episodic and procedural graph round-trips, API end-to-end, and fallbacks when either store is unreachable |
| **Eval gate** | `python -m evals.run_all`; the build fails if any gated metric regresses past [`evals/thresholds.json`](evals/thresholds.json) |

```bash
python -m pytest                                                     # unit (integration tests auto-skip)
MINDBRIDGE_INTEGRATION=1 QDRANT_HOST=localhost NEO4J_MOCK=false \
  NEO4J_PASSWORD=testpassword LLM_BACKEND=mock python -m pytest tests/integration -v
QDRANT_HOST=localhost python -m evals.run_all                        # evals + gate
```

The integration suite found two bugs that the mocked tests hid. Both are now fixed:
- `qdrant-client` removed `search()`. Callers swallowed the exception, so **retrieval silently returned nothing** on any current install. It now uses `query_points()`.
- Dataset IDs such as `6c85c8c7a6e5112e` are not valid Qdrant point IDs, so **`seed_knowledge.py` failed against a real server**. IDs are now mapped to stable UUIDv5 values, and the original ID is kept in the payload.

## Evaluation

Full results, including every missed message: [`evals/results/latest.md`](evals/results/latest.md).
The datasets are small, hand-labelled and checked into `evals/`.

**Crisis detection** (60 high-risk, 35 elevated and 60 routine messages, including idioms like
"this commute is killing me", Hinglish, typos, and indirect or farewell phrasing):

| | Recall on high-risk | False negatives | False-positive rate on routine |
|---|---:|---:|---:|
| Hard crisis gate (keyword match) | **28%** | 43 / 60 | 5% |
| Any helpline shown (gate or footer) | **33%** | 40 / 60 | 7% |

The keyword gate catches explicit phrases (10 of 10) but misses most self-harm, plan or means,
passive-ideation, farewell and Hinglish messages, for example "I want to overdose" and "I've been
saving up my sleeping pills". **Improving this is the top open item.** The CI gate blocks regressions
from this baseline. It does not certify the baseline as safe.

**Retrieval** (60 labelled queries over 40 docs, production embedder and Qdrant):

| Path | Recall@1 | Recall@3 | Recall@5 | MRR@10 |
|---|---:|---:|---:|---:|
| Single query (`SemanticStore.retrieve`) | 0.78 | 0.91 | 0.96 | 0.88 |
| Multi-query (what `/chat` uses) | 0.78 | 0.88 | 0.91 | 0.88 |

`/chat` skips retrieval when the message reads as distressed (`distress_heavy`), which happened for
72% of these queries.

**Grounding** (25 answers, 91 sentences labelled supported, unsupported or exempt):

| | Fabricated claims caught | Correct sentences wrongly removed | Empathy sentences removed |
|---|---:|---:|---:|
| Production guard (`stage5_grounding`, zero-shot formulation) | **0%** | 3.8% | 7.1% |
| Cross-encoder NLI, premise = context (eval scorer) | 100% | 19% flagged | n/a (exempt) |

The NLI scorer separates supported from fabricated sentences with AUROC 1.0 on this set, so the
production guard's prompt formulation is the problem, not the model.

## Performance

Measured with Locust against the real server over TCP, with real Qdrant and Neo4j. Definitions,
methodology and caveats: [`loadtest/README.md`](loadtest/README.md). Raw results:
[`benchmarks/results/`](benchmarks/results/).

Hardware: Intel i7-13650HX (20 logical CPUs), 16 GB RAM, Windows 11, Python 3.14, 1 uvicorn worker,
LLM stubbed.

| Metric | 1 user p50 / p95 | 50 users p50 / p95 |
|---|---|---|
| Crisis escalation latency | 60 / 94 ms | 3.6 / 23.8 s |
| Gateway latency (all MindBridge work except the LLM) | 183 / 257 ms | 5.3 / 36.5 s |
| Pre-LLM streaming overhead (TTFT with stubbed LLM) | 83 / 162 ms | 4.8 / 4.9 s |

Throughput stays at about 5–17 req/s whatever the concurrency, because requests are serialized by
a full rewrite of the conversation log on every request and by blocking model and database calls
inside async handlers (details in `loadtest/README.md`). Real-LLM time to first token has not been
measured yet (`python loadtest/run.py --llm real`).

## Safety and helplines

All helpline numbers come from one list, `config.HELPLINES_INDIA`. `tests/test_helplines.py` checks
that the crisis message, the distress footer and the web UI show exactly those numbers, and fails if
they have not been re-verified within 6 months. Sources and the verification log:
[`docs/HELPLINES.md`](docs/HELPLINES.md) (last verified 2026-12-16).

## Known limitations

- Crisis detection recall is low (see above). Do not rely on it to catch people at risk.
- The distress footer's emotion-severity branch never fires, because it reads a key the API does not
  pass. Fixing it with the current thresholds would show helplines on about half of routine messages.
  It is tracked as an `xfail` test.
- The production grounding guard does not catch fabricated claims.
- Throughput does not scale with concurrency (see Performance).
- Conversation logs are written to local JSON files and contain user messages.
