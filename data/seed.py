# data/seed.py
"""
Run once to populate Qdrant with the knowledge base.
Usage:  python -m data.seed
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from data.dummy_kb import KNOWLEDGE_BASE
from models.embedder import Embedder
from memory.semantic_store import SemanticStore
import config

def seed():
    print(f"Seeding {len(KNOWLEDGE_BASE)} documents into Qdrant...")
    embedder = Embedder()
    store    = SemanticStore(embedder)
    store.seed(KNOWLEDGE_BASE)
    print("Done. Collection ready.")

if __name__ == "__main__":
    seed()