# data/seed.py
import sys
import os
from datasets import load_dataset
from models.embedder import Embedder
from memory.semantic_store import SemanticStore
import config

# Ensure the project root is in the path for module imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def run_seeding():
    print("🚀 Initializing Seeding Pipeline...")
    embedder = Embedder()
    store = SemanticStore(embedder)

    # 1. Load the curated corpus from Hugging Face
    print("📦 Fetching 'openaimer-track-b-corpus' from Hugging Face...")
    dataset = load_dataset("Som92/openaimer-track-b-corpus", split='train')

    # 2. Map dataset columns to the MindBridge Memory schema
    # 'clean_response' contains the grounded therapeutic context
    documents = []
    for entry in dataset:
        documents.append({
            "id": entry["id_hash"],
            "text": entry["clean_response"], 
            "tags": entry.get("distress_tags", ["general"]),
            "source": entry.get("label_source", "HF_Corpus"),
            "metadata": {
                "valence": entry.get("valence"),
                "arousal": entry.get("arousal"),
                "risk": entry.get("risk_tier")
            }
        })

    # 3. Batch Ingest into Qdrant (Persistent Storage)
    print(f"🧠 Encoding and Ingesting {len(documents)} therapeutic examples...")
    store.seed(documents)
    
    print("✅ Seeding Complete. Semantic Memory is grounded.")

if __name__ == "__main__":
    run_seeding()