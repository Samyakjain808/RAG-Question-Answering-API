"""
Document upload API endpoint.

POST /upload — Accepts PDF and TXT files, validates them, stores locally,
and triggers background ingestion into the FAISS vector store.
"""

import os
import uuid
import logging
from datetime import datetime

from fastapi import APIRouter, UploadFile, File, BackgroundTasks, HTTPException

from app.core.config import get_settings
from app.core.rate_limit import limiter
from app.models.schemas import UploadResponse, DocumentStatusResponse, IngestionStatus
from app.workers.ingestion import ingest_document
from app.db.vector_store import get_vector_store

logger = logging.getLogger(__name__)
settings = get_settings()

router = APIRouter(tags=["Documents"])


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=202,
    summary="Upload a document for RAG indexing",
    description="Upload a PDF or TXT file. The document is saved and queued for "
                "background ingestion (text extraction → chunking → embedding → indexing).",
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="PDF or TXT file to upload"),
):
    """
    Upload a document for ingestion into the RAG pipeline.

    Returns immediately with a document ID. Ingestion runs in the background.
    Use GET /upload/status/{document_id} to check progress.
    """
    # ── Validate file extension ───────────────────────────────────────
    filename = file.filename or "unnamed_file"
    ext = os.path.splitext(filename)[1].lower()

    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {settings.ALLOWED_EXTENSIONS}",
        )

    # ── Validate file size ────────────────────────────────────────────
    content = await file.read()
    size_mb = len(content) / (1024 * 1024)

    if size_mb > settings.MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=400,
            detail=f"File too large ({size_mb:.1f}MB). Maximum: {settings.MAX_FILE_SIZE_MB}MB",
        )

    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    # ── Save file locally ─────────────────────────────────────────────
    document_id = str(uuid.uuid4())
    safe_filename = f"{document_id}_{filename}"
    file_path = os.path.join(settings.UPLOAD_DIR, safe_filename)

    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    with open(file_path, "wb") as f:
        f.write(content)

    logger.info(f"File saved: {safe_filename} ({size_mb:.2f}MB)")

    # ── Register document in vector store ─────────────────────────────
    store = get_vector_store()
    store.update_document_status(document_id, "pending")
    store._documents[document_id] = {
        "filename": filename,
        "status": "pending",
        "chunks_count": 0,
    }

    # ── Trigger background ingestion ──────────────────────────────────
    background_tasks.add_task(ingest_document, document_id, filename, file_path)

    return UploadResponse(
        document_id=document_id,
        filename=filename,
        status=IngestionStatus.PENDING,
        message=f"Document '{filename}' uploaded successfully. Ingestion started in background.",
        uploaded_at=datetime.utcnow(),
    )


@router.get(
    "/upload/status/{document_id}",
    response_model=DocumentStatusResponse,
    summary="Check document ingestion status",
)
async def get_document_status(document_id: str):
    """Check the ingestion status of a previously uploaded document."""
    store = get_vector_store()
    doc_info = store.get_document_status(document_id)

    if doc_info is None:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found")

    return DocumentStatusResponse(
        document_id=document_id,
        filename=doc_info.get("filename", "unknown"),
        status=IngestionStatus(doc_info.get("status", "pending")),
        chunks_created=doc_info.get("chunks_count", 0),
        error_message=doc_info.get("error"),
    )
