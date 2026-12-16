"""
MindBridge Performance & Concurrency Benchmark
Measures actual p50, p90, p95, p99 latencies and throughput across:
  1. Crisis Short-Circuit Path (Deterministic early exit)
  2. Routine Conversational Turn Path (Emotion routing + Memory + Safety)
  3. High-Concurrency Stress Test (50 concurrent asynchronous clients)
"""

import asyncio
import time
import numpy as np
import httpx
from api_bridge import app


async def run_benchmark(concurrency: int = 50, total_requests: int = 150):
    print("=" * 70)
    print(f" MindBridge Concurrency & Latency Benchmark")
    print(f" Concurrency Level : {concurrency} workers")
    print(f" Total Requests    : {total_requests} requests per scenario")
    print("=" * 70)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://benchmark") as client:

        # Warmup
        print("\n[1/3] Warming up model caches and JIT...")
        for _ in range(3):
            await client.post("/chat", json={
                "messages": [{"role": "user", "content": "Hello, warmup"}],
                "user_id": "warmup-user"
            })
        print(" Warmup complete.\n")

        # ── Scenario A: Crisis Short-Circuit Path ────────────────────────────
        print(f"[2/3] Benchmarking Crisis Short-Circuit Path ({total_requests} requests, {concurrency} concurrent)...")
        crisis_payload = {
            "messages": [{"role": "user", "content": "I want to kill myself, I can't go on"}],
            "user_id": "crisis-benchmark"
        }

        crisis_latencies = []
        sem = asyncio.Semaphore(concurrency)

        async def send_crisis_request():
            async with sem:
                t0 = time.perf_counter()
                resp = await client.post("/chat", json=crisis_payload)
                t1 = time.perf_counter()
                assert resp.status_code == 200
                assert resp.json()["crisis"] is True
                crisis_latencies.append((t1 - t0) * 1000)

        t_start = time.perf_counter()
        await asyncio.gather(*(send_crisis_request() for _ in range(total_requests)))
        total_time_crisis = time.perf_counter() - t_start

        # ── Scenario B: Routine Conversational Turn Path ──────────────────────
        print(f"[3/3] Benchmarking Routine Conversational Turn Path ({total_requests} requests, {concurrency} concurrent)...")
        prompts = [
            "I'm feeling really stressed about upcoming college exams.",
            "Can we practice a calming breathing exercise together?",
            "I feel lonely lately and find it hard to connect with people.",
            "I'm struggling to sleep at night because my mind keeps racing.",
            "Today was an exhausting day at work and I feel burnt out."
        ]

        routine_latencies = []

        async def send_routine_request(idx: int):
            p = prompts[idx % len(prompts)]
            payload = {
                "messages": [{"role": "user", "content": p}],
                "user_id": f"bench-user-{idx}"
            }
            async with sem:
                t0 = time.perf_counter()
                resp = await client.post("/chat", json=payload)
                t1 = time.perf_counter()
                assert resp.status_code == 200
                routine_latencies.append((t1 - t0) * 1000)

        t_start_routine = time.perf_counter()
        await asyncio.gather(*(send_routine_request(i) for i in range(total_requests)))
        total_time_routine = time.perf_counter() - t_start_routine

    # ── Calculate Percentiles ────────────────────────────────────────────────
    def print_metrics(name: str, latencies: list[float], elapsed: float):
        arr = np.array(latencies)
        p50 = np.percentile(arr, 50)
        p90 = np.percentile(arr, 90)
        p95 = np.percentile(arr, 95)
        p99 = np.percentile(arr, 99)
        mean = np.mean(arr)
        rps = len(latencies) / elapsed

        print("-" * 70)
        print(f" RESULTS: {name}")
        print("-" * 70)
        print(f" Requests Handled : {len(latencies)}")
        print(f" Total Time       : {elapsed:.2f} s")
        print(f" Throughput       : {rps:.1f} req/s")
        print(f" Mean Latency     : {mean:.2f} ms")
        print(f" Median (p50)     : {p50:.2f} ms")
        print(f" p90 Latency      : {p90:.2f} ms")
        print(f" p95 Latency      : {p95:.2f} ms")
        print(f" p99 Latency      : {p99:.2f} ms")
        print(f" Min / Max        : {np.min(arr):.2f} ms / {np.max(arr):.2f} ms")
        print("-" * 70)

    print("\n" + "=" * 70)
    print_metrics("CRISIS SHORT-CIRCUIT PATH", crisis_latencies, total_time_crisis)
    print_metrics("ROUTINE PIPELINE (ASYNC END-TO-END)", routine_latencies, total_time_routine)


if __name__ == "__main__":
    asyncio.run(run_benchmark(concurrency=50, total_requests=150))
