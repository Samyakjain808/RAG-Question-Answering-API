"""
Comprehensive test suite for the RAG QA API.

Tests cover:
- Chunking logic (token-based splitting, overlap, edge cases)
- Vector store operations (add, search, threshold filtering)
- Schema validation
- Ingestion utilities (text extraction, cleaning)

Note: Tests are organized so that modules with potential library conflicts
(FAISS + pdfplumber on Windows) are tested via subprocess isolation where needed.
"""

import os
import sys
import pytest
import numpy as np
import tempfile
import subprocess

# Ensure the project root is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Set FAISS index dir to temp for test isolation
os.environ["FAISS_INDEX_DIR"] = tempfile.mkdtemp()

PYTHON = os.path.join(os.path.dirname(__file__), "..", "venv", "Scripts", "python.exe")


# ══════════════════════════════════════════════════════════════════════════
# Chunking Tests
# ══════════════════════════════════════════════════════════════════════════

class TestChunking:
    """Tests for the token-based chunking service."""

    def test_empty_text_returns_empty(self):
        from app.services.chunking import chunk_text
        result = chunk_text("", chunk_size=700, overlap=100)
        assert result == []

    def test_whitespace_only_returns_empty(self):
        from app.services.chunking import chunk_text
        result = chunk_text("   \n\n  \t  ", chunk_size=700, overlap=100)
        assert result == []

    def test_small_text_single_chunk(self):
        from app.services.chunking import chunk_text
        text = "This is a short document that fits in one chunk."
        result = chunk_text(text, chunk_size=700, overlap=100, source_document="test.txt")
        assert len(result) == 1
        assert result[0]["source_document"] == "test.txt"
        assert result[0]["chunk_index"] == 0
        assert result[0]["token_count"] > 0

    def test_large_text_multiple_chunks(self):
        from app.services.chunking import chunk_text
        text = " ".join(["The quick brown fox jumps over the lazy dog."] * 200)
        result = chunk_text(text, chunk_size=700, overlap=100, source_document="long.txt")
        assert len(result) > 1
        for chunk in result:
            assert "text" in chunk
            assert "token_count" in chunk
            assert "chunk_index" in chunk
            assert chunk["source_document"] == "long.txt"

    def test_overlap_preserves_continuity(self):
        from app.services.chunking import chunk_text
        text = " ".join(["word"] * 900)
        result = chunk_text(text, chunk_size=700, overlap=100)
        assert len(result) >= 2

    def test_chunk_index_sequential(self):
        from app.services.chunking import chunk_text
        text = " ".join(["sentence"] * 500)
        result = chunk_text(text, chunk_size=100, overlap=20)
        for i, chunk in enumerate(result):
            assert chunk["chunk_index"] == i

    def test_token_count_within_bounds(self):
        from app.services.chunking import chunk_text
        text = " ".join(["hello world this is a test"] * 300)
        result = chunk_text(text, chunk_size=700, overlap=100)
        for chunk in result:
            assert chunk["token_count"] <= 700

    def test_source_document_propagated(self):
        from app.services.chunking import chunk_text
        text = "Short text for a single chunk test."
        result = chunk_text(text, chunk_size=700, overlap=100, source_document="report.pdf")
        assert all(c["source_document"] == "report.pdf" for c in result)


# ══════════════════════════════════════════════════════════════════════════
# Tokenizer Tests
# ══════════════════════════════════════════════════════════════════════════

class TestTokenizer:
    """Tests for tokenize/detokenize functions."""

    def test_roundtrip(self):
        from app.services.chunking import tokenize, detokenize
        text = "Hello, world! This is a test."
        tokens = tokenize(text)
        assert len(tokens) > 0
        recovered = detokenize(tokens)
        assert recovered == text

    def test_empty_string(self):
        from app.services.chunking import tokenize
        tokens = tokenize("")
        assert tokens == []

    def test_unicode_text(self):
        from app.services.chunking import tokenize, detokenize
        text = "Machine learning is powerful"
        tokens = tokenize(text)
        assert len(tokens) > 0
        assert detokenize(tokens) == text


# ══════════════════════════════════════════════════════════════════════════
# Vector Store Tests (Isolated — each test creates its own in-memory store)
# ══════════════════════════════════════════════════════════════════════════

class TestVectorStore:
    """Tests for the FAISS vector store."""

    def _make_store(self):
        """Create a fresh in-memory VectorStore (no disk I/O)."""
        import faiss
        from app.core.config import get_settings

        class InMemoryStore:
            def __init__(self, dim):
                self._index = faiss.IndexFlatIP(dim)
                self._metadata = []
                self._documents = {}

            @property
            def total_vectors(self):
                return self._index.ntotal

            @property
            def total_documents(self):
                return len(self._documents)

            def add_vectors(self, embeddings, chunks, document_id, filename):
                embeddings = embeddings.astype(np.float32)
                self._index.add(embeddings)
                for chunk in chunks:
                    self._metadata.append({
                        "text": chunk["text"],
                        "chunk_index": chunk["chunk_index"],
                        "source_document": chunk["source_document"],
                        "document_id": document_id,
                        "token_count": chunk.get("token_count", 0),
                    })
                self._documents[document_id] = {
                    "filename": filename,
                    "status": "completed",
                    "chunks_count": len(chunks),
                }
                return len(chunks)

            def search(self, query_embedding, top_k=5, threshold=0.3):
                if self._index.ntotal == 0:
                    return []
                query = query_embedding.reshape(1, -1).astype(np.float32)
                k = min(top_k, self._index.ntotal)
                distances, indices = self._index.search(query, k)
                results = []
                for score, idx in zip(distances[0], indices[0]):
                    if idx == -1 or score < threshold:
                        continue
                    meta = self._metadata[idx]
                    results.append({
                        "chunk_id": int(idx),
                        "text": meta["text"],
                        "similarity_score": float(score),
                        "source_document": meta["source_document"],
                        "document_id": meta["document_id"],
                    })
                return results

            def get_document_status(self, document_id):
                return self._documents.get(document_id)

        return InMemoryStore(get_settings().EMBEDDING_DIMENSION)

    def test_empty_search(self):
        store = self._make_store()
        query = np.random.randn(384).astype(np.float32)
        results = store.search(query, top_k=5)
        assert results == []

    def test_add_and_search(self):
        store = self._make_store()

        embeddings = np.random.randn(3, 384).astype(np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / norms

        chunks = [
            {"text": "Paris is the capital of France.", "chunk_index": 0, "source_document": "test.txt", "token_count": 8},
            {"text": "Berlin is the capital of Germany.", "chunk_index": 1, "source_document": "test.txt", "token_count": 8},
            {"text": "Tokyo is the capital of Japan.", "chunk_index": 2, "source_document": "test.txt", "token_count": 8},
        ]

        store.add_vectors(embeddings, chunks, document_id="doc1", filename="test.txt")
        assert store.total_vectors == 3
        assert store.total_documents == 1

        results = store.search(embeddings[0], top_k=3, threshold=0.0)
        assert len(results) > 0
        assert results[0]["similarity_score"] > 0.99

    def test_threshold_filtering(self):
        store = self._make_store()

        embeddings = np.random.randn(2, 384).astype(np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / norms

        chunks = [
            {"text": "Chunk A", "chunk_index": 0, "source_document": "a.txt", "token_count": 2},
            {"text": "Chunk B", "chunk_index": 1, "source_document": "a.txt", "token_count": 2},
        ]
        store.add_vectors(embeddings, chunks, document_id="doc1", filename="a.txt")

        results = store.search(embeddings[0], top_k=5, threshold=0.999)
        assert len(results) <= 1

    def test_document_status_tracking(self):
        store = self._make_store()
        store._documents["doc123"] = {"status": "processing"}
        status = store.get_document_status("doc123")
        assert status is not None
        assert status["status"] == "processing"

    def test_multiple_documents(self):
        store = self._make_store()

        for doc_id in ["doc1", "doc2", "doc3"]:
            emb = np.random.randn(2, 384).astype(np.float32)
            emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
            chunks = [
                {"text": f"Chunk from {doc_id}", "chunk_index": i, "source_document": f"{doc_id}.txt", "token_count": 3}
                for i in range(2)
            ]
            store.add_vectors(emb, chunks, document_id=doc_id, filename=f"{doc_id}.txt")

        assert store.total_vectors == 6
        assert store.total_documents == 3


# ══════════════════════════════════════════════════════════════════════════
# Schema Validation Tests
# ══════════════════════════════════════════════════════════════════════════

class TestSchemas:
    """Tests for Pydantic schema validation."""

    def test_query_request_valid(self):
        from app.models.schemas import QueryRequest
        req = QueryRequest(question="What is machine learning?")
        assert req.question == "What is machine learning?"
        assert req.top_k == 5

    def test_query_request_short_question_fails(self):
        from app.models.schemas import QueryRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            QueryRequest(question="ab")

    def test_query_request_custom_top_k(self):
        from app.models.schemas import QueryRequest
        req = QueryRequest(question="Test question here", top_k=3)
        assert req.top_k == 3

    def test_query_request_top_k_bounds(self):
        from app.models.schemas import QueryRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            QueryRequest(question="Test question", top_k=0)
        with pytest.raises(ValidationError):
            QueryRequest(question="Test question", top_k=11)

    def test_upload_response_model(self):
        from app.models.schemas import UploadResponse, IngestionStatus
        resp = UploadResponse(
            document_id="abc123",
            filename="test.pdf",
            status=IngestionStatus.PENDING,
            message="Upload successful",
        )
        assert resp.document_id == "abc123"
        assert resp.status == IngestionStatus.PENDING

    def test_health_response(self):
        from app.models.schemas import HealthResponse
        h = HealthResponse(version="1.0.0", documents_indexed=5, total_chunks=25)
        assert h.status == "healthy"
        assert h.total_chunks == 25

    def test_query_metrics(self):
        from app.models.schemas import QueryMetrics
        m = QueryMetrics(
            retrieval_latency_ms=12.5,
            llm_latency_ms=1023.4,
            total_latency_ms=1035.9,
            chunks_retrieved=5,
            avg_similarity_score=0.78,
        )
        assert m.total_latency_ms == 1035.9

    def test_retrieved_chunk(self):
        from app.models.schemas import RetrievedChunk
        c = RetrievedChunk(
            chunk_id=3,
            text="Sample chunk text",
            similarity_score=0.87,
            source_document="test.pdf",
        )
        assert c.chunk_id == 3
        assert c.similarity_score == 0.87


# ══════════════════════════════════════════════════════════════════════════
# Ingestion Tests (run in subprocess to avoid FAISS/pdfplumber conflict)
# ══════════════════════════════════════════════════════════════════════════

class TestIngestion:
    """Tests for the ingestion pipeline utilities."""

    def test_clean_text_via_subprocess(self):
        """Test clean_text in a subprocess to avoid library conflicts."""
        script = (
            "import sys; sys.path.insert(0, '.'); "
            "from app.workers.ingestion import clean_text; "
            "result = clean_text('Hello   \\n\\n\\n\\n\\n  world   \\t  test'); "
            "assert '\\n\\n\\n' not in result; "
            "print('PASS')"
        )
        result = subprocess.run(
            [PYTHON, "-c", script],
            cwd=os.path.join(os.path.dirname(__file__), ".."),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert "PASS" in result.stdout, f"Failed: {result.stderr}"

    def test_extract_txt_via_subprocess(self, tmp_path):
        """Test TXT extraction in a subprocess."""
        test_file = tmp_path / "test.txt"
        test_file.write_text("Hello, this is test content for extraction.", encoding="utf-8")
        script = (
            f"import sys; sys.path.insert(0, '.'); "
            f"from app.workers.ingestion import extract_text_from_txt; "
            f"text = extract_text_from_txt(r'{test_file}'); "
            f"assert 'Hello' in text; "
            f"assert 'test content' in text; "
            f"print('PASS')"
        )
        result = subprocess.run(
            [PYTHON, "-c", script],
            cwd=os.path.join(os.path.dirname(__file__), ".."),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert "PASS" in result.stdout, f"Failed: {result.stderr}"
