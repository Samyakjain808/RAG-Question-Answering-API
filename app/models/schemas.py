"""
Pydantic schemas for request/response validation.
Ensures strict typing across all API boundaries.
"""

from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime
from enum import Enum


# ── Enums ────────────────────────────────────────────────────────────────

class IngestionStatus(str, Enum):
    """Document ingestion pipeline status values."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


# ── Upload Schemas ───────────────────────────────────────────────────────

class UploadResponse(BaseModel):
    """Response returned after a successful document upload."""
    document_id: str = Field(..., description="Unique identifier for the uploaded document")
    filename: str = Field(..., description="Original filename")
    status: IngestionStatus = Field(default=IngestionStatus.PENDING, description="Current ingestion status")
    message: str = Field(..., description="Human-readable status message")
    uploaded_at: datetime = Field(default_factory=datetime.utcnow)


class DocumentStatusResponse(BaseModel):
    """Response for checking document ingestion status."""
    document_id: str
    filename: str
    status: IngestionStatus
    chunks_created: int = 0
    error_message: Optional[str] = None


# ── Query Schemas ────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """Request body for the /query endpoint."""
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="The question to ask against the uploaded documents",
        examples=["What is the main topic of the document?"],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Number of relevant chunks to retrieve (1-10)",
    )


class RetrievedChunk(BaseModel):
    """A single retrieved chunk with metadata."""
    chunk_id: int = Field(..., description="Index of the chunk in the vector store")
    text: str = Field(..., description="The chunk text content")
    similarity_score: float = Field(..., description="Cosine similarity score (0-1)")
    source_document: str = Field(..., description="Source document filename")


class QueryMetrics(BaseModel):
    """Performance metrics for a single query."""
    retrieval_latency_ms: float = Field(..., description="Time to retrieve relevant chunks (ms)")
    llm_latency_ms: float = Field(..., description="Time for Gemini to generate response (ms)")
    total_latency_ms: float = Field(..., description="Total end-to-end latency (ms)")
    chunks_retrieved: int = Field(..., description="Number of chunks returned by retriever")
    avg_similarity_score: float = Field(..., description="Average similarity across retrieved chunks")


class QueryResponse(BaseModel):
    """Full response for a /query request."""
    answer: str = Field(..., description="Generated answer from Gemini")
    source_chunks: list[RetrievedChunk] = Field(default_factory=list, description="Retrieved context chunks")
    metrics: QueryMetrics = Field(..., description="Performance metrics for this query")
    question: str = Field(..., description="Original question echoed back")


# ── Health Check ─────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    version: str
    documents_indexed: int = 0
    total_chunks: int = 0
