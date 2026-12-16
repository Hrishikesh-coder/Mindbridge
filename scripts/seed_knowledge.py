import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import load_dataset

import config
from memory.semantic_store import SemanticStore, collection_info

DATASET_ID = "Som92/openaimer-track-b-corpus"


def _as_tags(value):
    if value is None:
        return ["general"]
    if isinstance(value, list):
        return [str(v) for v in value if v]
    return [str(value)]


def build_documents(split: str, limit: int | None = None) -> list[dict]:
    dataset = load_dataset(DATASET_ID, split=split)
    documents: list[dict] = []

    for idx, row in enumerate(dataset):
        text = (row.get("clean_response") or "").strip()
        if not text:
            continue

        documents.append(
            {
                "id": row.get("id_hash") or f"hf-{idx}",
                "text": text,
                "tags": _as_tags(row.get("distress_tags")),
                "source": row.get("label_source") or "Som92/openaimer-track-b-corpus",
                "metadata": {
                    "dataset": DATASET_ID,
                    "split": split,
                    "row_index": idx,
                    "valence": row.get("valence"),
                    "arousal": row.get("arousal"),
                    "risk_tier": row.get("risk_tier"),
                },
            }
        )

        if limit is not None and len(documents) >= limit:
            break

    return documents


def main():
    parser = argparse.ArgumentParser(description="Seed Qdrant from Hugging Face dataset")
    parser.add_argument("--split", default="train", help="Dataset split to ingest")
    parser.add_argument("--limit", type=int, default=None, help="Optional max rows to ingest")
    parser.add_argument("--batch-size", type=int, default=64, help="Qdrant upsert batch size")
    args = parser.parse_args()

    if config.QDRANT_HOST == ":memory:":
        print("[seed] Warning: QDRANT_HOST is ':memory:' so data will be lost on restart.")

    print(f"[seed] Loading dataset: {DATASET_ID} ({args.split})")
    docs = build_documents(args.split, args.limit)
    if not docs:
        print("[seed] No valid rows found to ingest.")
        return

    print(f"[seed] Collection before: {collection_info()}")
    store = SemanticStore()
    stored = store.seed(docs, batch_size=args.batch_size)
    print(f"[seed] Stored {stored}/{len(docs)} documents")
    print(f"[seed] Collection after:  {collection_info()}")


if __name__ == "__main__":
    main()