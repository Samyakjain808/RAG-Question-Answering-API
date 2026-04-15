"""
Application configuration using Pydantic Settings.
Centralizes all environment variables and tunable parameters.
"""

import os
from pathlib import Path
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables or .env file.
    All RAG pipeline parameters are configurable here.
    """

    # ── Application ──────────────────────────────────────────────────────
    APP_NAME: str = "RAG Question Answering API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    # ── Google Gemini ────────────────────────────────────────────────────
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.5-flash"

    # ── Embedding Model ──────────────────────────────────────────────────
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384  # Matches all-MiniLM-L6-v2 output

    # ── Chunking Parameters ──────────────────────────────────────────────
    CHUNK_SIZE_TOKENS: int = 700    # Balances context completeness & retrieval precision
    CHUNK_OVERLAP_TOKENS: int = 100 # Prevents context loss across chunk boundaries

    # ── Retrieval Parameters ─────────────────────────────────────────────
    TOP_K: int = 5                        # Number of chunks to retrieve
    SIMILARITY_THRESHOLD: float = 0.3     # Minimum cosine similarity score

    # ── Rate Limiting ────────────────────────────────────────────────────
    RATE_LIMIT: str = "5/minute"  # 5 requests per minute per IP

    # ── File Storage ─────────────────────────────────────────────────────
    UPLOAD_DIR: str = str(Path(__file__).resolve().parent.parent.parent / "data" / "uploads")
    FAISS_INDEX_DIR: str = str(Path(__file__).resolve().parent.parent.parent / "data" / "faiss_index")

    # ── Logging ──────────────────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = str(Path(__file__).resolve().parent.parent.parent / "data" / "app.log")

    # ── Allowed file types ───────────────────────────────────────────────
    ALLOWED_EXTENSIONS: list[str] = [".pdf", ".txt"]
    MAX_FILE_SIZE_MB: int = 50

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True


def get_settings() -> Settings:
    """
    Cached settings instance. Ensures settings are loaded once
    and reused across the application lifecycle.
    """
    settings = Settings()

    # Ensure required directories exist
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    os.makedirs(settings.FAISS_INDEX_DIR, exist_ok=True)

    return settings
