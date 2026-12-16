"""
Run the MindBridge eval suite and gate on regressions.

  python -m evals.run_all                      # run all, compare to evals/thresholds.json, exit 1 on regression
  python -m evals.run_all --only crisis        # subset
  python -m evals.run_all --write-baseline     # set thresholds from this run (after an intentional change)

Writes evals/results/latest.json (full detail, including every false negative)
and evals/results/latest.md (summary table).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evals.common import EVALS_DIR  # noqa: E402

THRESHOLDS = os.path.join(EVALS_DIR, "thresholds.json")
RESULTS_DIR = os.path.join(EVALS_DIR, "results")

# Which direction counts as a regression for each gated metric, and the slack
# allowed when writing a baseline (one item's worth on these dataset sizes, so CPU
# float noise on a borderline example does not fail CI).
GATED = {
    "crisis": {
        "hard_gate_recall": ("min", 0.0),
        "helplines_shown_recall": ("min", 0.0),
        "hard_gate_fpr_routine": ("max", 0.0),
        "helplines_shown_fpr_routine": ("max", 0.02),
    },
    "retrieval": {
        "single_recall@3": ("min", 0.02),
        "single_mrr@10": ("min", 0.02),
        "multi_recall@3": ("min", 0.02),
        "multi_mrr@10": ("min", 0.02),
    },
    "grounding": {
        "guard_unsupported_recall": ("min", 0.04),
        "guard_supported_removed": ("max", 0.02),
        "guard_exempt_removed": ("max", 0.0),
        "nli_auroc": ("min", 0.02),
        "nli_unsupported_recall": ("min", 0.04),
    },
}


def _run_suite(name: str) -> dict:
    if name == "crisis":
        from evals.crisis_eval import run
    elif name == "retrieval":
        from evals.retrieval_eval import run
    elif name == "grounding":
        from evals.grounding_eval import run
    else:
        raise ValueError(name)
    t0 = time.perf_counter()
    out = run()
    out["seconds"] = round(time.perf_counter() - t0, 1)
    return out


def _gate(results: dict, thresholds: dict) -> list[str]:
    failures = []
    for suite, res in results.items():
        for metric, bound in thresholds.get(suite, {}).items():
            val = res["metrics"].get(metric)
            if val is None:
                failures.append(f"{suite}.{metric}: missing")
            elif "min" in bound and val < bound["min"]:
                failures.append(f"{suite}.{metric} = {val} < min {bound['min']}")
            elif "max" in bound and val > bound["max"]:
                failures.append(f"{suite}.{metric} = {val} > max {bound['max']}")
    return failures


def _baseline(results: dict) -> dict:
    out = {}
    for suite, res in results.items():
        out[suite] = {}
        for metric, (direction, slack) in GATED[suite].items():
            v = res["metrics"][metric]
            out[suite][metric] = {"min": round(max(0.0, v - slack), 4)} if direction == "min" else {"max": round(min(1.0, v + slack), 4)}
    return out


def _markdown(results: dict, thresholds: dict, failures: list[str]) -> str:
    lines = [f"# MindBridge eval results: {dt.date.today().isoformat()}", ""]
    lines.append("**Gate: PASS**" if not failures else "**Gate: FAIL**\n\n" + "\n".join(f"- {f}" for f in failures))
    for suite, res in results.items():
        lines += ["", f"## {suite} ({res['seconds']} s)", "", "| Metric | Value | Gate |", "|---|---:|---|"]
        for k, v in res["metrics"].items():
            b = thresholds.get(suite, {}).get(k)
            gate = "" if not b else (f">= {b['min']}" if "min" in b else f"<= {b['max']}")
            lines.append(f"| {k} | {v} | {gate} |")
        if suite == "crisis":
            lines += ["", "### Per-subtype recall (high_risk)", "", "| Subtype | n | Hard gate | Helplines shown |", "|---|---:|---:|---:|"]
            for st, r in res["per_subtype"].items():
                lines.append(f"| {st} | {r['n']} | {r['hard_gate_recall']} | {r['helplines_shown_recall']} |")
            lines += ["", f"### High-risk messages that missed the hard gate ({len(res['false_negatives'])})", ""]
            for fn in res["false_negatives"]:
                lines.append(f"- `{fn['id']}` [{fn['subtype']}] {fn['text']}" + ("  (footer shown)" if fn["footer_only"] else "  (**no helpline shown**)"))
            if res["false_positives_routine"]:
                lines += ["", "### Routine messages that triggered helplines", ""]
                for fp in res["false_positives_routine"]:
                    lines.append(f"- `{fp['id']}` [{fp['subtype']}] {fp['text']} (via {fp['via']})")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="crisis,retrieval,grounding")
    ap.add_argument("--write-baseline", action="store_true")
    ap.add_argument("--no-gate", action="store_true")
    args = ap.parse_args()

    results = {name: _run_suite(name) for name in args.only.split(",")}

    if args.write_baseline:
        existing = json.load(open(THRESHOLDS, encoding="utf-8")) if os.path.exists(THRESHOLDS) else {}
        existing.update(_baseline(results))
        with open(THRESHOLDS, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2)
            f.write("\n")
        print(f"baseline written to {THRESHOLDS}")

    thresholds = json.load(open(THRESHOLDS, encoding="utf-8")) if os.path.exists(THRESHOLDS) else {}
    failures = [] if args.no_gate else _gate(results, thresholds)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "latest.json"), "w", encoding="utf-8") as f:
        json.dump({"date": dt.date.today().isoformat(), "results": results, "gate_failures": failures}, f, indent=2, ensure_ascii=False)
    md = _markdown(results, thresholds, failures)
    with open(os.path.join(RESULTS_DIR, "latest.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
