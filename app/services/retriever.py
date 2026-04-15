"""
Retriever service — bridges the query embedding with FAISS search.

Handles:
- Query embedding generation
- Vector store search with configurable top-k and threshold
- Empty result handling
- Similarity score aggregation for metrics
"""

import time
import logging
import numpy as np

from app.services.embedding import get_query_embedding
from app.db.vector_store import get_vector_store
from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


def retrieve_relevant_chunks(
    query: str,
    top_k: int | None = None,
    threshold: float | None = None,
) -> tuple[list[dict], float]:
    """
    Retrieve the most relevant document chunks for a given query.

    Args:
        query: The user's question.
        top_k: Number of chunks to retrieve (defaults to settings.TOP_K).
        threshold: Minimum similarity score (defaults to settings.SIMILARITY_THRESHOLD).

    Returns:
        Tuple of (results_list, retrieval_latency_ms).
        Each result dict contains: chunk_id, text, similarity_score, source_document.
    """
    top_k = top_k or settings.TOP_K
    threshold = threshold or settings.SIMILARITY_THRESHOLD

    store = get_vector_store()

    # Check if store has any vectors
    if store.total_vectors == 0:
        logger.warning("No documents indexed — returning empty results")
        return [], 0.0

    # Measure retrieval latency
    start_time = time.perf_counter()

    # Generate query embedding
    query_embedding = get_query_embedding(query)

    # Search FAISS index
    results = store.search(
        query_embedding=query_embedding,
        top_k=top_k,
        threshold=threshold,
    )

    latency_ms = (time.perf_counter() - start_time) * 1000

    # Log retrieval metrics
    if results:
        scores = [r["similarity_score"] for r in results]
        logger.info(
            f"Retrieved {len(results)} chunks for query "
            f"(latency={latency_ms:.1f}ms, "
            f"scores={[f'{s:.3f}' for s in scores]})"
        )
    else:
        logger.warning(
            f"No chunks above threshold ({threshold}) for query: "
            f"'{query[:80]}...' (latency={latency_ms:.1f}ms)"
        )

    return results, latency_ms
