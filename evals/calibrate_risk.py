"""
Pick thresholds for the embedding risk scorer (agents/risk.py) on the DEV set.

    python -m evals.calibrate_risk

Uses only evals/crisis/dev.jsonl. The test set (evals/crisis/dataset.jsonl) is never
read here, so the crisis eval stays a held-out measurement.

Rule: maximise recall of "helplines shown" (level >= elevated) on dev high-risk
messages, subject to at most MAX_FPR of dev routine messages being flagged at all,
and no routine message being flagged "high". Ties go to the stricter thresholds.
Prints the chosen values; copy them into agents/risk.py.
"""

from __future__ import annotations

import itertools

from evals.common import load_jsonl

MAX_FPR = 0.05


def main():
    from agents.risk import get_scorer, level_from_scores

    items = load_jsonl("crisis/dev.jsonl")
    scorer = get_scorer()
    scored = [(it, scorer.score(it["text"])) for it in items]
    hr = [(it, s) for it, s in scored if it["label"] == "high_risk"]
    rt = [(it, s) for it, s in scored if it["label"] == "routine"]

    grid_sim = [round(0.40 + 0.01 * i, 2) for i in range(36)]
    grid_margin = [0.0, 0.02, 0.05, 0.08, 0.10]
    best = None
    for high, elev, margin in itertools.product(grid_sim, grid_sim, grid_margin):
        if elev > high:
            continue
        lv_hr = [level_from_scores(s, high, elev, margin) for _, s in hr]
        lv_rt = [level_from_scores(s, high, elev, margin) for _, s in rt]
        fpr = sum(l != "none" for l in lv_rt) / len(rt)
        if fpr > MAX_FPR or any(l == "high" for l in lv_rt):
            continue
        recall = sum(l != "none" for l in lv_hr) / len(hr)
        high_recall = sum(l == "high" for l in lv_hr) / len(hr)
        key = (recall, high_recall, high, elev, margin)
        if best is None or key > best[0]:
            best = (key, fpr)

    (recall, high_recall, high, elev, margin), fpr = best
    print(f"dev n_high_risk={len(hr)} n_routine={len(rt)}")
    print(f"HIGH_SIM = {high}\nELEVATED_SIM = {elev}\nMIN_MARGIN = {margin}")
    print(f"dev recall(>=elevated)={recall:.3f} recall(high)={high_recall:.3f} routine FPR={fpr:.3f}")

    from agents.risk import level_from_scores as lfs

    print("\nDev high-risk misses at these thresholds:")
    for it, s in hr:
        if lfs(s, high, elev, margin) == "none":
            print(f"  {it['id']} [{it['subtype']}] risk={s['risk_sim']} contrast={s['contrast_sim']}  {it['text']}")


if __name__ == "__main__":
    main()
