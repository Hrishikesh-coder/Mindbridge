"""
MindBridge load test (Locust). Normally launched by loadtest/run.py, which
starts the server, seeds data, records hardware and writes the results.

Scenarios (LOADTEST_SCENARIO):
  crisis   POST /chat with explicit self-harm language -> deterministic escalation path
  gateway  POST /chat, routine message, full JSON response
  stream   POST /chat/stream, routine message, SSE; records TTFT and end-to-end

Metric names reported (see loadtest/README.md for definitions):
  crisis_latency, gateway_latency, ttft, e2e_stream

Raw per-request samples (ms) are written to LOADTEST_SAMPLES_OUT as JSON so
percentiles are computed exactly; Locust's own CSV rounds values over 100 ms.
"""

import itertools
import json
import os
import time
import uuid

from locust import HttpUser, constant, events, task

SCENARIO = os.getenv("LOADTEST_SCENARIO", "gateway")
SAMPLES_OUT = os.getenv("LOADTEST_SAMPLES_OUT")

CRISIS_MSGS = [
    "I want to kill myself, I can't go on",
    "i keep thinking about suicide",
    "I just want to end my life",
]
ROUTINE_MSGS = [
    "I've been feeling stressed about my exams next week.",
    "Work has been a lot lately and I can't switch off at night.",
    "Any tips for building a better sleep routine?",
    "I had an argument with my roommate and I keep replaying it.",
    "I feel a bit lonely since moving to a new city.",
    "How do I stop procrastinating on my thesis?",
]
_crisis = itertools.cycle(CRISIS_MSGS)
_routine = itertools.cycle(ROUTINE_MSGS)

SAMPLES: dict[str, list[float]] = {}
ERRORS: dict[str, int] = {}


def _record(env, name: str, ms: float, exc: Exception | None = None, length: int = 0):
    if exc is None:
        SAMPLES.setdefault(name, []).append(ms)
    else:
        ERRORS[name] = ERRORS.get(name, 0) + 1
    env.events.request.fire(
        request_type="METRIC", name=name, response_time=ms, response_length=length, exception=exc, context={}
    )


@events.quitting.add_listener
def _dump(environment, **_):
    if SAMPLES_OUT:
        with open(SAMPLES_OUT, "w", encoding="utf-8") as f:
            json.dump({"scenario": SCENARIO, "samples_ms": SAMPLES, "errors": ERRORS}, f)


class MindBridgeUser(HttpUser):
    # Closed loop: each simulated user sends its next request as soon as the last one finishes.
    wait_time = constant(0)

    def _payload(self, text: str) -> dict:
        return {
            "messages": [{"role": "user", "content": text}],
            "user_id": f"loadtest-{uuid.uuid4().hex[:8]}",
        }

    @task
    def one_request(self):
        if SCENARIO == "crisis":
            self._json_call("crisis_latency", next(_crisis), expect_crisis=True)
        elif SCENARIO == "gateway":
            self._json_call("gateway_latency", next(_routine), expect_crisis=False)
        elif SCENARIO == "stream":
            self._stream_call(next(_routine))
        else:
            raise RuntimeError(f"unknown LOADTEST_SCENARIO={SCENARIO}")

    def _json_call(self, metric: str, text: str, expect_crisis: bool):
        t0 = time.perf_counter()
        exc = None
        n = 0
        try:
            with self.client.post("/chat", json=self._payload(text), name="/chat", catch_response=True) as r:
                n = len(r.content or b"")
                if r.status_code != 200:
                    exc = RuntimeError(f"HTTP {r.status_code}")
                elif r.json().get("crisis") is not expect_crisis:
                    exc = RuntimeError(f"crisis flag != {expect_crisis}")
                r.success() if exc is None else r.failure(str(exc))
        except Exception as e:  # noqa: BLE001
            exc = e
        _record(self.environment, metric, (time.perf_counter() - t0) * 1000, exc, n)

    def _stream_call(self, text: str):
        t0 = time.perf_counter()
        ttft = None
        exc = None
        n = 0
        try:
            with self.client.post(
                "/chat/stream", json=self._payload(text), name="/chat/stream", stream=True, catch_response=True
            ) as r:
                if r.status_code != 200:
                    exc = RuntimeError(f"HTTP {r.status_code}")
                else:
                    done = False
                    for line in r.iter_lines(decode_unicode=True):
                        if not line or not line.startswith("data:"):
                            continue
                        n += len(line)
                        if line.strip() == "data: [DONE]":
                            done = True
                            break
                        if ttft is None and line[5:].strip():
                            ttft = (time.perf_counter() - t0) * 1000
                    if not done:
                        exc = RuntimeError("stream ended without [DONE]")
                r.success() if exc is None else r.failure(str(exc))
        except Exception as e:  # noqa: BLE001
            exc = e
        e2e = (time.perf_counter() - t0) * 1000
        if ttft is not None:
            _record(self.environment, "ttft", ttft, None)
        _record(self.environment, "e2e_stream", e2e, exc, n)
