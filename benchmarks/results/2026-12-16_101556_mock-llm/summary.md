# MindBridge benchmark: 2026-12-16T04:45:56+00:00

Definitions: [loadtest/README.md](../../../loadtest/README.md). LLM backend: **mock**.

| Metric | Users | n | Errors | Throughput (req/s) | p50 ms | p90 ms | p95 ms | p99 ms | max ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| crisis_latency | 1 | 503 | 0 | 16.77 | 59.7 | 86.3 | 93.8 | 106.0 | 214.3 |
| crisis_latency | 10 | 361 | 0 | 12.03 | 789.4 | 1005.9 | 1023.1 | 1054.4 | 1056.2 |
| crisis_latency | 50 | 296 | 0 | 9.87 | 3639.3 | 7128.9 | 23760.4 | 33883.6 | 34205.8 |
| gateway_latency | 1 | 151 | 0 | 5.03 | 183.3 | 244.5 | 257.1 | 276.6 | 321.7 |
| gateway_latency | 10 | 161 | 0 | 5.37 | 1889.4 | 2192.7 | 2345.7 | 2367.3 | 3481.3 |
| gateway_latency | 50 | 190 | 0 | 6.33 | 5328.0 | 31734.7 | 36501.4 | 38077.6 | 38432.6 |
| ttft | 1 | 319 | 0 | 10.63 | 83.2 | 142.0 | 162.4 | 174.9 | 190.0 |
| e2e_stream | 1 | 319 | 0 | 10.63 | 83.4 | 142.2 | 162.7 | 175.2 | 190.3 |
| ttft | 10 | 304 | 0 | 10.13 | 963.1 | 1042.1 | 1084.2 | 1903.1 | 1911.1 |
| e2e_stream | 10 | 304 | 0 | 10.13 | 963.4 | 1042.4 | 1084.5 | 1903.4 | 1911.3 |
| ttft | 50 | 351 | 0 | 11.7 | 4774.5 | 4876.9 | 4890.7 | 4933.5 | 5087.8 |
| e2e_stream | 50 | 351 | 0 | 11.7 | 4774.8 | 4877.2 | 4891.0 | 4933.8 | 5088.1 |

## Environment

- **timestamp_utc**: 2026-12-16T04:45:56+00:00
- **git_commit**: 29e417d-dirty
- **os**: Windows 11 (10.0.26300)
- **cpu**: 13th Gen Intel(R) Core(TM) i7-13650HX
- **logical_cpus**: 20
- **ram_gb**: 15.7
- **gpu_used**: False
- **python**: 3.14.4
- **backing_services**: {'qdrant': 'qdrant/qdrant:v1.20.0', 'neo4j': 'neo4j:5.26-community'}
- **server**: uvicorn, 1 worker, 127.0.0.1 (load generator on the same machine)
- **llm_backend**: mock
- **qdrant_host**: localhost
- **neo4j**: real
- **packages**: fastapi 0.141.1, uvicorn 0.52.4, locust 2.48.0, qdrant-client 1.20.1, neo4j 6.4.1, sentence-transformers 5.6.0, transformers 5.8.0, torch 2.12.1

## Settings

`python loadtest/run.py --llm mock --users 1,10,50 --duration 30 --scenarios crisis,gateway,stream --qdrant-host localhost`
