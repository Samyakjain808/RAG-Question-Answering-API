"""
Token-based text chunking service.

Uses tiktoken (cl100k_base encoding) for accurate token counting rather than
naive character splitting. This ensures chunks respect model token limits.

Design Decisions:
- Chunk size: 700 tokens — balances context completeness with retrieval precision.
  Too small → fragmented context; too large → diluted relevance signals.
- Overlap: 100 tokens — prevents information loss at chunk boundaries.
  Sentences spanning two chunks are preserved in both, ensuring the retriever
  can find context even when it falls on a boundary.
"""

import tiktoken
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Use cl100k_base encoding (GPT-4 / modern tokenizer)
ENCODING = tiktoken.get_encoding("cl100k_base")


def tokenize(text: str) -> list[int]:
    """Convert text to token IDs using cl100k_base encoding."""
    return ENCODING.encode(text)


def detokenize(tokens: list[int]) -> str:
    """Convert token IDs back to text."""
    return ENCODING.decode(tokens)


def chunk_text(
    text: str,
    chunk_size: int = 700,
    overlap: int = 100,
    source_document: str = "unknown",
) -> list[dict]:
    """
    Split text into overlapping token-based chunks.

    Args:
        text: The full document text to chunk.
        chunk_size: Maximum tokens per chunk (default: 700).
        overlap: Number of overlapping tokens between consecutive chunks (default: 100).
        source_document: Filename for metadata tracking.

    Returns:
        List of chunk dictionaries with text, token count, and metadata.

    Strategy:
        Token-based splitting ensures consistent chunk sizes regardless of
        character encoding. The sliding window approach with overlap preserves
        cross-boundary context, which is critical for retrieval quality.
    """
    if not text or not text.strip():
        logger.warning(f"Empty text received for chunking from '{source_document}'")
        return []

    # Clean whitespace
    text = " ".join(text.split())

    tokens = tokenize(text)
    total_tokens = len(tokens)

    if total_tokens == 0:
        return []

    # If the entire document fits in one chunk, return as-is
    if total_tokens <= chunk_size:
        logger.info(
            f"Document '{source_document}' fits in single chunk ({total_tokens} tokens)"
        )
        return [
            {
                "text": text,
                "token_count": total_tokens,
                "chunk_index": 0,
                "source_document": source_document,
            }
        ]

    chunks = []
    start = 0
    chunk_index = 0

    while start < total_tokens:
        end = min(start + chunk_size, total_tokens)
        chunk_tokens = tokens[start:end]
        chunk_text_content = detokenize(chunk_tokens)

        chunks.append(
            {
                "text": chunk_text_content,
                "token_count": len(chunk_tokens),
                "chunk_index": chunk_index,
                "source_document": source_document,
            }
        )

        # Advance by (chunk_size - overlap) to create sliding window
        start += chunk_size - overlap
        chunk_index += 1

    logger.info(
        f"Document '{source_document}': {total_tokens} tokens → {len(chunks)} chunks "
        f"(size={chunk_size}, overlap={overlap})"
    )

    return chunks
