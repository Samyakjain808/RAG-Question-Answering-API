"""
FAISS vector store management.

Handles the lifecycle of the FAISS index: creation, insertion, search, and persistence.
Uses IndexFlatIP (inner product) which, combined with L2-normalized embeddings,
is equivalent to cosine similarity search.
"""

import os
import json
import logging
import threading
import numpy as np
import faiss

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# Thread lock for safe concurrent access to the FAISS index
_lock = threading.Lock()


class VectorStore:
    """
    Singleton-style FAISS vector store with metadata tracking.

    The store maintains:
    - A FAISS index for fast similarity search
    - A metadata registry mapping vector IDs to chunk text and source info
    - Persistence to disk for durability across restarts
    """

    def __init__(self):
        self._index: faiss.IndexFlatIP | None = None
        self._metadata: list[dict] = []
        self._documents: dict[str, dict] = {}  # doc_id → {filename, status, chunks_count}
        self._initialize()

    def _initialize(self):
        """Load existing index from disk or create a new one."""
        index_path = os.path.join(settings.FAISS_INDEX_DIR, "index.faiss")
        meta_path = os.path.join(settings.FAISS_INDEX_DIR, "metadata.json")
        docs_path = os.path.join(settings.FAISS_INDEX_DIR, "documents.json")

        if os.path.exists(index_path) and os.path.exists(meta_path):
            logger.info("Loading existing FAISS index from disk...")
            self._index = faiss.read_index(index_path)
            with open(meta_path, "r", encoding="utf-8") as f:
                self._metadata = json.load(f)
            if os.path.exists(docs_path):
                with open(docs_path, "r", encoding="utf-8") as f:
                    self._documents = json.load(f)
            logger.info(
                f"Loaded index with {self._index.ntotal} vectors, "
                f"{len(self._documents)} documents"
            )
        else:
            logger.info("Creating new FAISS index...")
            self._index = faiss.IndexFlatIP(settings.EMBEDDING_DIMENSION)
            self._metadata = []
            self._documents = {}

    def add_vectors(
        self,
        embeddings: np.ndarray,
        chunks: list[dict],
        document_id: str,
        filename: str,
    ) -> int:
        """
        Add embedding vectors and their metadata to the store.

        Args:
            embeddings: numpy array of shape (n, embedding_dim).
            chunks: List of chunk dicts with 'text', 'chunk_index', 'source_document'.
            document_id: Unique document identifier.
            filename: Original filename.

        Returns:
            Number of vectors added.
        """
        if embeddings.size == 0:
            return 0

        with _lock:
            # Ensure float32 for FAISS
            embeddings = embeddings.astype(np.float32)

            # Add to FAISS index
            self._index.add(embeddings)

            # Store metadata for each vector
            for chunk in chunks:
                self._metadata.append(
                    {
                        "text": chunk["text"],
                        "chunk_index": chunk["chunk_index"],
                        "source_document": chunk["source_document"],
                        "document_id": document_id,
                        "token_count": chunk.get("token_count", 0),
                    }
                )

            # Track document
            self._documents[document_id] = {
                "filename": filename,
                "status": "completed",
                "chunks_count": len(chunks),
            }

            # Persist to disk
            self._save()

        logger.info(
            f"Added {len(chunks)} vectors for document '{filename}' (ID: {document_id})"
        )
        return len(chunks)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        threshold: float = 0.3,
    ) -> list[dict]:
        """
        Search for the most similar chunks to the query.

        Args:
            query_embedding: 1D numpy array of the query embedding.
            top_k: Maximum number of results to return.
            threshold: Minimum similarity score to include a result.

        Returns:
            List of result dicts with 'text', 'similarity_score', 'source_document', etc.
        """
        if self._index is None or self._index.ntotal == 0:
            logger.warning("Search called on empty index")
            return []

        with _lock:
            # Reshape for FAISS: (1, dim)
            query = query_embedding.reshape(1, -1).astype(np.float32)

            # Search — returns (distances, indices) arrays
            # For IndexFlatIP with normalized vectors, distances == cosine similarity
            k = min(top_k, self._index.ntotal)
            distances, indices = self._index.search(query, k)

            results = []
            for score, idx in zip(distances[0], indices[0]):
                if idx == -1:
                    continue
                if score < threshold:
                    continue

                meta = self._metadata[idx]
                results.append(
                    {
                        "chunk_id": int(idx),
                        "text": meta["text"],
                        "similarity_score": float(score),
                        "source_document": meta["source_document"],
                        "document_id": meta["document_id"],
                        "chunk_index": meta["chunk_index"],
                    }
                )

        return results

    def _save(self):
        """Persist index and metadata to disk."""
        os.makedirs(settings.FAISS_INDEX_DIR, exist_ok=True)

        index_path = os.path.join(settings.FAISS_INDEX_DIR, "index.faiss")
        meta_path = os.path.join(settings.FAISS_INDEX_DIR, "metadata.json")
        docs_path = os.path.join(settings.FAISS_INDEX_DIR, "documents.json")

        faiss.write_index(self._index, index_path)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self._metadata, f, ensure_ascii=False)
        with open(docs_path, "w", encoding="utf-8") as f:
            json.dump(self._documents, f, ensure_ascii=False)

        logger.debug("FAISS index and metadata saved to disk")

    @property
    def total_vectors(self) -> int:
        """Total number of vectors in the index."""
        return self._index.ntotal if self._index else 0

    @property
    def total_documents(self) -> int:
        """Total number of indexed documents."""
        return len(self._documents)

    def get_document_status(self, document_id: str) -> dict | None:
        """Get status info for a specific document."""
        return self._documents.get(document_id)

    def update_document_status(self, document_id: str, status: str, error: str = None):
        """Update the processing status of a document."""
        with _lock:
            if document_id not in self._documents:
                self._documents[document_id] = {}
            self._documents[document_id]["status"] = status
            if error:
                self._documents[document_id]["error"] = error
            self._save()


# ── Singleton Instance ────────────────────────────────────────────────────

_store_instance: VectorStore | None = None
_store_lock = threading.Lock()


def get_vector_store() -> VectorStore:
    """Get or create the singleton VectorStore instance."""
    global _store_instance
    if _store_instance is None:
        with _store_lock:
            if _store_instance is None:
                _store_instance = VectorStore()
    return _store_instance
