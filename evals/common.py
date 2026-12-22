"""Shared helpers for the MindBridge evaluation harness."""

from __future__ import annotations

import json
import os
import sys

EVALS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(EVALS_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def load_jsonl(rel_path: str) -> list[dict]:
    with open(os.path.join(EVALS_DIR, rel_path), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus() -> dict[str, str]:
    """Retrieval / grounding corpus: data/dummy_kb.py (kb001-kb010) + data/coping_library.jsonl (kb011-kb040)."""
    from data.dummy_kb import KNOWLEDGE_BASE

    docs = {d["id"]: d["text"] for d in KNOWLEDGE_BASE}
    for d in _load_library():
        assert d["id"] not in docs, f"duplicate doc id {d['id']}"
        docs[d["id"]] = d["text"]
    return docs


def rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _load_library() -> list[dict]:
    from memory.knowledge_graph import load_library_jsonl

    return load_library_jsonl()
