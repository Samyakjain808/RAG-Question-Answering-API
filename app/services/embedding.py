"""
Embedding service using Sentence Transformers.

Runs entirely locally — no external API calls for embeddings.
Uses 'all-MiniLM-L6-v2' by default: fast, small (80MB), and produces
384-dimensional embeddings with excellent semantic quality.
"""

import logging
import numpy as np
from sentence_transformers import SentenceTransformer
from functools import lru_cache

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


@lru_cache(maxsize=1)
def _load_model() -> SentenceTransformer:
    """
    Load and cache the SentenceTransformer model.
    Model is downloaded on first use and cached locally by the library.
    """
    logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL_NAME}")
    model = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)
    logger.info(
        f"Model loaded. Embedding dimension: {model.get_sentence_embedding_dimension()}"
    )
    return model


def get_embeddings(texts: list[str]) -> np.ndarray:
    """
    Generate embeddings for a list of texts.

    Args:
        texts: List of text strings to embed.

    Returns:
        numpy array of shape (n_texts, embedding_dim) with L2-normalized vectors.
    """
    if not texts:
        return np.array([])

    model = _load_model()

    # normalize_embeddings=True ensures cosine similarity == dot product
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 50,
        batch_size=64,
    )

    logger.info(f"Generated embeddings for {len(texts)} texts → shape {embeddings.shape}")
    return embeddings


def get_query_embedding(query: str) -> np.ndarray:
    """
    Generate embedding for a single query string.

    Args:
        query: The search query text.

    Returns:
        1D numpy array of shape (embedding_dim,).
    """
    model = _load_model()
    embedding = model.encode(
        [query],
        normalize_embeddings=True,
    )
    return embedding[0]


def get_embedding_dimension() -> int:
    """Return the dimensionality of the loaded model's embeddings."""
    model = _load_model()
    return model.get_sentence_embedding_dimension()
