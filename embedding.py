# embedding.py — Singleton embedding model loader
# Prevents loading the ~100MB model multiple times across modules.

import logging
from sentence_transformers import SentenceTransformer

logger = logging.getLogger("embedding")

_model: SentenceTransformer | None = None

MODEL_NAME = "all-MiniLM-L6-v2"


def get_embedding_model() -> SentenceTransformer:
    """Return the shared embedding model instance (lazy-loaded)."""
    global _model
    if _model is None:
        logger.info("Loading embedding model: %s", MODEL_NAME)
        _model = SentenceTransformer(MODEL_NAME)
        logger.info("Embedding model loaded")
    return _model
