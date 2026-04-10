# models/embedder.py
from sentence_transformers import SentenceTransformer
import config

class Embedder:
    """
    Thin wrapper around SentenceTransformer.
    Single instance is shared across the app — load once, reuse everywhere.
    """

    def __init__(self, model_name: str = config.EMBEDDER_MODEL):
        self._model = SentenceTransformer(model_name)

    def encode(self, text: str) -> list[float]:
        return self._model.encode(text, normalize_embeddings=True).tolist()

    def encode_batch(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode(texts, normalize_embeddings=True).tolist()