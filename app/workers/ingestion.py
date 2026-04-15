"""
Background document ingestion worker.

Handles the full pipeline from raw file to indexed vectors:
1. Text extraction (PDF via pdfplumber, TXT via file read)
2. Text cleaning
3. Token-based chunking
4. Embedding generation
5. FAISS index insertion

Designed to run as a FastAPI BackgroundTask so uploads return immediately.
"""

import os
import re
import logging

import pdfplumber

from app.core.config import get_settings
from app.services.chunking import chunk_text
from app.services.embedding import get_embeddings
from app.db.vector_store import get_vector_store

logger = logging.getLogger(__name__)
settings = get_settings()


def extract_text_from_pdf(file_path: str) -> str:
    """
    Extract text from a PDF file using pdfplumber.

    pdfplumber is chosen over PyPDF2/PyMuPDF for its superior handling
    of complex layouts, tables, and text extraction accuracy.
    """
    text_parts = []
    try:
        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
                else:
                    logger.warning(f"No text extracted from page {page_num} of {file_path}")

        full_text = "\n\n".join(text_parts)
        logger.info(f"Extracted {len(full_text)} characters from PDF ({len(text_parts)} pages)")
        return full_text

    except Exception as e:
        logger.error(f"PDF extraction failed for {file_path}: {e}")
        raise


def extract_text_from_txt(file_path: str) -> str:
    """Read text from a plain text file with encoding fallback."""
    encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]

    for encoding in encodings:
        try:
            with open(file_path, "r", encoding=encoding) as f:
                text = f.read()
            logger.info(f"Read {len(text)} characters from TXT (encoding: {encoding})")
            return text
        except (UnicodeDecodeError, UnicodeError):
            continue

    raise ValueError(f"Could not decode file {file_path} with any supported encoding")


def clean_text(text: str) -> str:
    """
    Clean extracted text for better chunking and retrieval.

    Removes:
    - Excessive whitespace and newlines
    - Non-printable characters
    - Headers/footers artifacts (page numbers, etc.)
    """
    # Remove non-printable characters (keep newlines and tabs)
    text = re.sub(r"[^\x20-\x7E\n\t]", " ", text)

    # Collapse multiple spaces
    text = re.sub(r"[ \t]+", " ", text)

    # Collapse multiple newlines into double newlines (paragraph breaks)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Strip leading/trailing whitespace from each line
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Remove very short lines (likely headers/footers/page numbers)
    lines = text.split("\n")
    cleaned_lines = [line for line in lines if len(line) > 3 or line == ""]
    text = "\n".join(cleaned_lines)

    return text.strip()


def ingest_document(document_id: str, filename: str, file_path: str):
    """
    Full ingestion pipeline for a single document.

    This function is designed to run as a background task.
    It handles failures gracefully and updates document status.

    Args:
        document_id: Unique identifier for tracking.
        filename: Original filename (used for metadata).
        file_path: Absolute path to the uploaded file.
    """
    store = get_vector_store()

    try:
        # Update status to processing
        store.update_document_status(document_id, "processing")
        logger.info(f"Starting ingestion for '{filename}' (ID: {document_id})")

        # ── Step 1: Extract text ──────────────────────────────────────
        ext = os.path.splitext(filename)[1].lower()
        if ext == ".pdf":
            raw_text = extract_text_from_pdf(file_path)
        elif ext == ".txt":
            raw_text = extract_text_from_txt(file_path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        if not raw_text.strip():
            raise ValueError(f"No text content extracted from '{filename}'")

        # ── Step 2: Clean text ────────────────────────────────────────
        cleaned_text = clean_text(raw_text)
        logger.info(
            f"Text cleaned: {len(raw_text)} → {len(cleaned_text)} characters"
        )

        # ── Step 3: Chunk text ────────────────────────────────────────
        chunks = chunk_text(
            text=cleaned_text,
            chunk_size=settings.CHUNK_SIZE_TOKENS,
            overlap=settings.CHUNK_OVERLAP_TOKENS,
            source_document=filename,
        )

        if not chunks:
            raise ValueError(f"No chunks generated from '{filename}'")

        logger.info(f"Created {len(chunks)} chunks from '{filename}'")

        # ── Step 4: Generate embeddings ───────────────────────────────
        chunk_texts = [c["text"] for c in chunks]
        embeddings = get_embeddings(chunk_texts)

        # ── Step 5: Store in FAISS ────────────────────────────────────
        added = store.add_vectors(
            embeddings=embeddings,
            chunks=chunks,
            document_id=document_id,
            filename=filename,
        )

        logger.info(
            f"✓ Ingestion complete for '{filename}': "
            f"{added} chunks indexed (total vectors: {store.total_vectors})"
        )

    except Exception as e:
        logger.error(f"✗ Ingestion failed for '{filename}': {e}", exc_info=True)
        store.update_document_status(document_id, "failed", error=str(e))
