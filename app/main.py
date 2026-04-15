"""
RAG Question Answering API — Main Application Entry Point.

Production-ready FastAPI application with:
- Document upload and background ingestion
- Semantic search over FAISS vector store
- Grounded answer generation via Google Gemini
- Rate limiting, health checks, and structured logging
"""

import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.core.config import get_settings
from app.core.rate_limit import limiter
from app.api import upload, query
from app.db.vector_store import get_vector_store
from app.models.schemas import HealthResponse

settings = get_settings()

# ── Logging Configuration ────────────────────────────────────────────────

def setup_logging():
    """Configure structured logging to console and optionally to file."""
    log_format = (
        "%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s"
    )
    handlers = [logging.StreamHandler(sys.stdout)]

    # Optional file logging
    if settings.LOG_FILE:
        try:
            import os
            os.makedirs(os.path.dirname(settings.LOG_FILE), exist_ok=True)
            file_handler = logging.FileHandler(settings.LOG_FILE, encoding="utf-8")
            handlers.append(file_handler)
        except Exception:
            pass  # File logging is optional — don't fail startup

    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
        format=log_format,
        handlers=handlers,
    )

    # Silence noisy libraries
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)


setup_logging()
logger = logging.getLogger(__name__)


# ── Application Lifespan ─────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.
    - Startup: Initialize vector store, pre-load embedding model.
    - Shutdown: Cleanup resources.
    """
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")

    # Pre-initialize the vector store (loads FAISS index if exists)
    store = get_vector_store()
    logger.info(
        f"Vector store ready: {store.total_vectors} vectors, "
        f"{store.total_documents} documents"
    )

    # Pre-load the embedding model (downloads on first use)
    try:
        from app.services.embedding import get_embedding_dimension
        dim = get_embedding_dimension()
        logger.info(f"Embedding model loaded (dimension: {dim})")
    except Exception as e:
        logger.warning(f"Embedding model pre-load failed (will load on first use): {e}")

    yield

    logger.info("Shutting down application...")


# ── FastAPI Application ──────────────────────────────────────────────────

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "A production-ready Retrieval-Augmented Generation (RAG) API. "
        "Upload documents (PDF/TXT), ask questions, and receive accurate, "
        "context-grounded answers powered by FAISS and Google Gemini."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── Middleware ────────────────────────────────────────────────────────────

# Rate Limiting
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS (permissive for development; restrict in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ───────────────────────────────────────────────────────────────

app.include_router(upload.router, prefix="", tags=["Documents"])
app.include_router(query.router, prefix="", tags=["Query"])


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Health check endpoint",
)
async def health_check():
    """Returns application health status and index statistics."""
    store = get_vector_store()
    return HealthResponse(
        status="healthy",
        version=settings.APP_VERSION,
        documents_indexed=store.total_documents,
        total_chunks=store.total_vectors,
    )


@app.get("/", tags=["System"])
async def root():
    """Root endpoint — API information."""
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "upload": "POST /upload",
            "query": "POST /query",
            "status": "GET /upload/status/{document_id}",
            "health": "GET /health",
        },
    }
