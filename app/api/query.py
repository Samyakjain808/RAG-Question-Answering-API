"""
Query API endpoint.

POST /query — Accepts a question, retrieves relevant context from FAISS,
generates an answer via Gemini, and returns the full response with metrics.
"""

import time
import logging
from fastapi import APIRouter, HTTPException, Request

from app.core.rate_limit import limiter
from app.models.schemas import (
    QueryRequest,
    QueryResponse,
    QueryMetrics,
    RetrievedChunk,
)
from app.services.retriever import retrieve_relevant_chunks
from app.services.generator import generate_answer
from app.db.vector_store import get_vector_store

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Query"])


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask a question against uploaded documents",
    description="Retrieves relevant chunks from the vector store, passes them as "
                "context to Gemini, and returns a grounded answer with performance metrics.",
)
@limiter.limit("5/minute")
async def query_documents(request: Request, body: QueryRequest):
    """
    RAG Question Answering pipeline:
    1. Embed the question
    2. Retrieve top-k similar chunks from FAISS
    3. Pass context + question to Gemini
    4. Return answer with source chunks and metrics
    """
    total_start = time.perf_counter()

    # ── Pre-flight check ──────────────────────────────────────────────
    store = get_vector_store()
    if store.total_vectors == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents have been indexed yet. Please upload documents first.",
        )

    # ── Step 1 & 2: Retrieve relevant chunks ──────────────────────────
    try:
        results, retrieval_latency_ms = retrieve_relevant_chunks(
            query=body.question,
            top_k=body.top_k,
        )
    except Exception as e:
        logger.error(f"Retrieval failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Retrieval error: {str(e)}")

    # ── Handle empty retrieval ────────────────────────────────────────
    if not results:
        total_ms = (time.perf_counter() - total_start) * 1000
        return QueryResponse(
            answer="I don't know based on the provided documents. No relevant context was found.",
            source_chunks=[],
            metrics=QueryMetrics(
                retrieval_latency_ms=round(retrieval_latency_ms, 2),
                llm_latency_ms=0.0,
                total_latency_ms=round(total_ms, 2),
                chunks_retrieved=0,
                avg_similarity_score=0.0,
            ),
            question=body.question,
        )

    # ── Step 3: Generate answer with Gemini ───────────────────────────
    try:
        answer, llm_latency_ms = generate_answer(
            context_chunks=results,
            query=body.question,
        )
    except Exception as e:
        logger.error(f"Generation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"LLM generation error: {str(e)}")

    # ── Build response ────────────────────────────────────────────────
    total_ms = (time.perf_counter() - total_start) * 1000

    source_chunks = [
        RetrievedChunk(
            chunk_id=r["chunk_id"],
            text=r["text"][:500] + "..." if len(r["text"]) > 500 else r["text"],
            similarity_score=round(r["similarity_score"], 4),
            source_document=r["source_document"],
        )
        for r in results
    ]

    scores = [r["similarity_score"] for r in results]
    avg_score = sum(scores) / len(scores) if scores else 0.0

    metrics = QueryMetrics(
        retrieval_latency_ms=round(retrieval_latency_ms, 2),
        llm_latency_ms=round(llm_latency_ms, 2),
        total_latency_ms=round(total_ms, 2),
        chunks_retrieved=len(results),
        avg_similarity_score=round(avg_score, 4),
    )

    # ── Log metrics ───────────────────────────────────────────────────
    logger.info(
        f"Query completed | "
        f"retrieval={metrics.retrieval_latency_ms}ms | "
        f"llm={metrics.llm_latency_ms}ms | "
        f"total={metrics.total_latency_ms}ms | "
        f"chunks={metrics.chunks_retrieved} | "
        f"avg_sim={metrics.avg_similarity_score}"
    )

    return QueryResponse(
        answer=answer,
        source_chunks=source_chunks,
        metrics=metrics,
        question=body.question,
    )
