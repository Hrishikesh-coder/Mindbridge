"""
Reproducible MindBridge benchmark runner.

  1. Starts the real API with uvicorn on a TCP port (no in-process ASGI shortcut).
  2. Seeds the knowledge base through POST /seed and warms up the models.
  3. Runs each Locust scenario headless at each concurrency level.
  4. Writes results.json and summary.md under benchmarks/results/<run-id>/,
     including hardware, OS, Python and package versions, git commit and the exact
     settings, so anyone can rerun it and compare.

Usage (from repo root, backing services from docker-compose.test.yml running):
  python loadtest/run.py                                   # LLM stubbed, real Qdrant + Neo4j
  python loadtest/run.py --llm real                        # needs QWEN_API_KEY / OPENROUTER_API_KEY
  python loadtest/run.py --users 1,50 --duration 60 --scenarios crisis,gateway,stream
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from importlib import metadata

import httpx
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCUSTFILE = os.path.join(ROOT, "loadtest", "locustfile.py")
sys.path.insert(0, ROOT)

METRICS_BY_SCENARIO = {
    "crisis": ["crisis_latency"],
    "gateway": ["gateway_latency"],
    "stream": ["ttft", "e2e_stream"],
}


# ── Environment capture ────────────────────────────────────────────────────

def _cpu_name() -> str:
    try:
        if sys.platform == "win32":
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True, text=True, timeout=20,
            ).stdout.strip()
            return out or platform.processor()
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001
        pass
    return platform.processor() or "unknown"


def _ram_gb() -> float | None:
    try:
        import psutil

        return round(psutil.virtual_memory().total / 1024**3, 1)
    except Exception:  # noqa: BLE001
        return None


def _git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "*.py"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def _versions() -> dict:
    out = {}
    for pkg in ["fastapi", "uvicorn", "locust", "qdrant-client", "neo4j", "sentence-transformers", "transformers", "torch"]:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _docker_images() -> dict:
    out = {}
    if not shutil.which("docker"):
        return out
    try:
        res = subprocess.run(["docker", "ps", "--format", "{{.Image}}"], capture_output=True, text=True, timeout=20)
        for img in res.stdout.split():
            if "qdrant" in img or "neo4j" in img:
                out["qdrant" if "qdrant" in img else "neo4j"] = img
    except Exception:  # noqa: BLE001
        pass
    return out


def environment_info(args) -> dict:
    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "cpu": _cpu_name(),
        "logical_cpus": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "gpu_used": False,
        "python": platform.python_version(),
        "packages": _versions(),
        "backing_services": _docker_images(),
        "server": "uvicorn, 1 worker, 127.0.0.1 (load generator on the same machine)",
        "llm_backend": args.llm,
        "qdrant_host": args.qdrant_host,
        "neo4j": "real" if not args.neo4j_mock else "mock",
    }


# ── Server lifecycle ───────────────────────────────────────────────────────

def start_server(args, logdir: str) -> subprocess.Popen:
    env = os.environ.copy()
    env.update(
        {
            "LLM_BACKEND": "mock" if args.llm == "mock" else env.get("LLM_BACKEND", ""),
            "QDRANT_HOST": args.qdrant_host,
            "NEO4J_MOCK": "true" if args.neo4j_mock else "false",
            "NEO4J_PASSWORD": env.get("NEO4J_PASSWORD", "testpassword"),
            "CONVERSATION_LOG_PATH": os.path.join(logdir, "conversation_log.json"),
            "COUNSEL_EVAL_LOG_PATH": os.path.join(logdir, "counsel_eval_records.json"),
            "PAST_MEMORY_FROM_LOG": "false",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
        }
    )
    if args.llm != "mock" and not env["LLM_BACKEND"]:
        env.pop("LLM_BACKEND")
    out = open(os.path.join(logdir, "server.log"), "w", encoding="utf-8")
    cmd = [sys.executable, "-m", "uvicorn", "api_bridge:app", "--host", "127.0.0.1", "--port", str(args.port),
           "--workers", "1", "--log-level", "warning", "--no-access-log"]
    return subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)


def wait_ready(base: str, timeout: float = 180):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(f"{base}/health", timeout=5).status_code == 200:
                return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1)
    raise RuntimeError("server did not become ready")


def seed_and_warm(base: str):
    from data.dummy_kb import KNOWLEDGE_BASE

    info = httpx.get(f"{base}/qdrant/info", timeout=30).json()
    if not info.get("points_count"):
        for doc in KNOWLEDGE_BASE:
            httpx.post(f"{base}/seed", json={"text": doc["text"], "source": doc["id"]}, timeout=120).raise_for_status()
    msg = {"messages": [{"role": "user", "content": "Hello, warming up."}], "user_id": "warmup"}
    for _ in range(5):
        httpx.post(f"{base}/chat", json=msg, timeout=120).raise_for_status()
        with httpx.stream("POST", f"{base}/chat/stream", json=msg, timeout=120) as r:
            for _ in r.iter_lines():
                pass


# ── Locust run + stats ─────────────────────────────────────────────────────

def run_locust(base: str, scenario: str, users: int, duration: int, outdir: str) -> dict:
    samples_path = os.path.join(outdir, f"samples_{scenario}_u{users}.json")
    env = os.environ.copy()
    env.update({"LOADTEST_SCENARIO": scenario, "LOADTEST_SAMPLES_OUT": samples_path})
    cmd = [
        sys.executable, "-m", "locust", "-f", LOCUSTFILE, "--headless", "--host", base,
        "-u", str(users), "-r", str(users), "-t", f"{duration}s", "--only-summary",
        "--stop-timeout", "30", "--loglevel", "WARNING",
    ]
    print(f"  -> {scenario:8s} users={users:<3d} {duration}s", flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    with open(os.path.join(outdir, f"locust_{scenario}_u{users}.log"), "w", encoding="utf-8") as f:
        f.write(proc.stdout + "\n" + proc.stderr)
    with open(samples_path, encoding="utf-8") as f:
        raw = json.load(f)

    result = {}
    for metric in METRICS_BY_SCENARIO[scenario]:
        xs = np.array(raw["samples_ms"].get(metric, []), dtype=float)
        errs = raw["errors"].get(metric, 0)
        if xs.size == 0:
            result[metric] = {"n": 0, "errors": errs}
            continue
        result[metric] = {
            "n": int(xs.size),
            "errors": int(errs),
            "throughput_rps": round(xs.size / duration, 2),
            "mean_ms": round(float(xs.mean()), 1),
            "p50_ms": round(float(np.percentile(xs, 50)), 1),
            "p90_ms": round(float(np.percentile(xs, 90)), 1),
            "p95_ms": round(float(np.percentile(xs, 95)), 1),
            "p99_ms": round(float(np.percentile(xs, 99)), 1),
            "max_ms": round(float(xs.max()), 1),
        }
    return result


def write_summary(outdir: str, env_info: dict, args, results: dict):
    with open(os.path.join(outdir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"environment": env_info, "settings": vars(args), "results": results}, f, indent=2)

    lines = [
        f"# MindBridge benchmark: {env_info['timestamp_utc']}",
        "",
        "Definitions: [loadtest/README.md](../../../loadtest/README.md). "
        f"LLM backend: **{env_info['llm_backend']}**.",
        "",
        "| Metric | Users | n | Errors | Throughput (req/s) | p50 ms | p90 ms | p95 ms | p99 ms | max ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, metrics in results.items():
        _, users = key.rsplit("_u", 1)
        for metric, r in metrics.items():
            if not r.get("n"):
                lines.append(f"| {metric} | {users} | 0 | {r.get('errors', 0)} | | | | | | |")
                continue
            lines.append(
                f"| {metric} | {users} | {r['n']} | {r['errors']} | {r['throughput_rps']} | {r['p50_ms']} | "
                f"{r['p90_ms']} | {r['p95_ms']} | {r['p99_ms']} | {r['max_ms']} |"
            )
    lines += [
        "",
        "## Environment",
        "",
        *[f"- **{k}**: {v}" for k, v in env_info.items() if k != "packages"],
        f"- **packages**: " + ", ".join(f"{k} {v}" for k, v in env_info["packages"].items()),
        "",
        "## Settings",
        "",
        f"`python loadtest/run.py --llm {args.llm} --users {args.users} --duration {args.duration} "
        f"--scenarios {args.scenarios} --qdrant-host {args.qdrant_host}"
        + (" --neo4j-mock" if args.neo4j_mock else "") + "`",
        "",
    ]
    with open(os.path.join(outdir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", choices=["mock", "real"], default="mock")
    ap.add_argument("--users", default="1,50", help="comma-separated concurrency levels")
    ap.add_argument("--duration", type=int, default=30, help="seconds per scenario per level")
    ap.add_argument("--scenarios", default="crisis,gateway,stream")
    ap.add_argument("--qdrant-host", default="localhost", help="'localhost' (real server) or ':memory:'")
    ap.add_argument("--neo4j-mock", action="store_true", help="use in-process episodic store instead of Neo4j")
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--out", default=None, help="output dir (default benchmarks/results/<timestamp>)")
    args = ap.parse_args()

    run_id = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S") + f"_{args.llm}-llm"
    outdir = args.out or os.path.join(ROOT, "benchmarks", "results", run_id)
    os.makedirs(outdir, exist_ok=True)
    base = f"http://127.0.0.1:{args.port}"

    env_info = environment_info(args)
    print(f"Benchmark -> {outdir}\n  {env_info['cpu']} | {env_info['logical_cpus']} logical CPUs | {env_info['ram_gb']} GB")

    with tempfile.TemporaryDirectory() as logdir:
        server = start_server(args, logdir)
        try:
            wait_ready(base)
            seed_and_warm(base)
            results = {}
            for scenario in args.scenarios.split(","):
                for users in [int(u) for u in args.users.split(",")]:
                    results[f"{scenario}_u{users}"] = run_locust(base, scenario, users, args.duration, outdir)
        finally:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
            shutil.copy(os.path.join(logdir, "server.log"), os.path.join(outdir, "server.log"))

    write_summary(outdir, env_info, args, results)
    print(open(os.path.join(outdir, "summary.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
