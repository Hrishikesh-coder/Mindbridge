# Load testing and latency metrics

`loadtest/run.py` starts the real API with uvicorn on a TCP port, seeds the knowledge base, warms
up the models, runs each [Locust](https://locust.io) scenario at each concurrency level, and writes
`benchmarks/results/<run-id>/` containing `summary.md`, `results.json`, raw per-request samples,
Locust logs and the server log.

```bash
docker compose -f docker-compose.test.yml up -d       # Qdrant v1.20 + Neo4j 5.26
pip install -r requirements-dev.txt
python loadtest/run.py                                # LLM stubbed, users 1,50, 30 s per cell
python loadtest/run.py --users 1,10,50 --duration 60
python loadtest/run.py --llm real                     # real TTFT; needs QWEN_API_KEY or OPENROUTER_API_KEY in .env
```

## Metric definitions

All latencies are **client-observed wall-clock times** measured by the load generator over loopback
TCP. They are not measured in-process. Percentiles are exact (numpy, linear interpolation) over every
request in the run.

| Metric | Endpoint | Starts | Stops | What it includes |
|---|---|---|---|---|
| **Crisis escalation latency** (`crisis_latency`) | `POST /chat`, message contains a crisis keyword | request sent | full JSON response received | keyword gate, escalation message, conversation-log write. No model inference. |
| **Gateway latency** (`gateway_latency`) | `POST /chat`, routine message, **LLM stubbed** (`LLM_BACKEND=mock`, returns instantly) | request sent | full JSON response received | everything MindBridge itself adds: Neo4j episode lookup, emotion classifier, multi-query embedding + Qdrant search, prompt build, output guards, Neo4j turn write, log writes. Excludes LLM provider time by construction. |
| **Time to first token** (`ttft`) | `POST /chat/stream`, routine message | request sent | first non-empty SSE `data:` event received | with `--llm mock`: the pre-LLM overhead of the streaming path. With `--llm real`: that overhead + provider queueing + first-token generation. **Only `--llm real` numbers are TTFT in the usual sense.** |
| **End-to-end stream latency** (`e2e_stream`) | `POST /chat/stream` | request sent | `data: [DONE]` received | full streamed reply. With a mock LLM it is about equal to `ttft`. |
| **Throughput** | per scenario | | | successful requests ÷ scenario duration |

**Load model:** closed loop. N simulated users start together and each sends its next request as soon
as the previous one finishes (no think time). Each cell runs for 30 s after 5 warm-up requests per
endpoint. Every request uses a fresh `user_id`. Conversation logs go to a temp dir that starts
empty for each run.

## Caveats

- The load generator and the server share one machine, so at high concurrency they compete for CPU.
- One uvicorn worker. Results are for a single process, not a scaled deployment.
- Hardware, OS, Python and package versions, backing-service images and the git commit are recorded
  in every `summary.md`. Compare runs only on the same hardware.

## Results

See [`benchmarks/results/`](../benchmarks/results/). The latest run with the LLM stubbed is
[`2026-12-16_101556_mock-llm`](../benchmarks/results/2026-12-16_101556_mock-llm/summary.md) on an
Intel i7-13650HX (20 logical CPUs, 16 GB RAM), Windows 11, Python 3.14.

| Metric | 1 user p50 / p95 | 10 users p50 / p95 | 50 users p50 / p95 | Throughput at 50 users |
|---|---|---|---|---|
| Crisis escalation | 60 / 94 ms | 789 / 1,023 ms | 3,639 / 23,760 ms | 9.9 req/s |
| Gateway (LLM stubbed) | 183 / 257 ms | 1,889 / 2,346 ms | 5,328 / 36,501 ms | 6.3 req/s |
| Stream pre-LLM overhead (`ttft`, mock) | 83 / 162 ms | 963 / 1,084 ms | 4,775 / 4,891 ms | 11.7 req/s |

**What this shows:** throughput stays flat (about 5–17 req/s) as concurrency rises, so requests are
processed one after another and extra users only add queueing time. Measured causes:

1. **Conversation log rewrite on every request.** `append_chat_turn` re-reads and rewrites the whole
   `conversation_log.json` (`indent=2`) under a global lock, synchronously, inside the async handler.
   It costs 76–144 ms per call once a few hundred turns are logged, and grows with the file. The crisis
   decision itself (`is_crisis`) takes **1.1 µs**. Nearly all crisis-path latency is this log write.
2. **Blocking work in `async def` handlers.** The emotion classifier, sentence embedding, the sync Qdrant
   client and the sync Neo4j driver all run on the event loop, so one request blocks every other.
3. **A new Neo4j driver per request** in `api_bridge.get_graph_context`.

Real-LLM TTFT and end-to-end latency have not been measured yet: no API key was available for this
run. Use `python loadtest/run.py --llm real`.

> `benchmark.py` in the repo root drives the app through `httpx.ASGITransport` (in-process, no socket,
> no HTTP server). It does not measure gateway latency, and its numbers should not be quoted.
