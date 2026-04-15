"""
Gemini LLM integration for answer generation.

Uses the google-generativeai package for grounded Q&A generation.
The prompt is strictly designed to prevent hallucination — the model
is instructed to answer ONLY from the provided context.

Why Gemini?
- Free tier with generous rate limits for development
- Strong instruction-following capability
- Fast inference latency
- Competitive quality with GPT-3.5-turbo for grounded QA tasks
"""

import time
import logging
import google.generativeai as genai

from app.core.config import get_settings

logger = logging.getLogger(__name__)

def _configure_gemini():
    """Configure the Gemini API key. Called before each generation to ensure fresh key."""
    settings = get_settings()
    genai.configure(api_key=settings.GEMINI_API_KEY)


# ── Strict Grounded QA Prompt ────────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful, precise question-answering assistant.

STRICT RULES:
1. Answer ONLY from the provided context below.
2. If the answer is not in the context, respond with exactly: "I don't know based on the provided documents."
3. Do NOT add information, opinions, or explanations beyond what the context states.
4. If the context partially answers the question, provide only what is supported.
5. Cite which part of the context supports your answer when possible.
6. Keep answers concise and factual."""


def build_prompt(context: str, query: str) -> str:
    """
    Build the grounded QA prompt with retrieved context.

    Args:
        context: Concatenated relevant chunks from the vector store.
        query: The user's question.

    Returns:
        Formatted prompt string for Gemini.
    """
    return f"""{SYSTEM_PROMPT}

---

Context:
{context}

---

Question:
{query}

Answer:"""


def generate_answer(context_chunks: list[dict], query: str) -> tuple[str, float]:
    """
    Generate a grounded answer using Gemini.

    Args:
        context_chunks: List of retrieved chunk dicts (each with 'text' key).
        query: The user's question.

    Returns:
        Tuple of (generated_answer, llm_latency_ms).
    """
    # Handle empty context gracefully
    if not context_chunks:
        return (
            "I don't know based on the provided documents. "
            "No relevant context was found for your question.",
            0.0,
        )

    # Build context from retrieved chunks
    context_parts = []
    for i, chunk in enumerate(context_chunks, 1):
        source = chunk.get("source_document", "unknown")
        context_parts.append(f"[Source: {source} | Chunk {i}]\n{chunk['text']}")

    context = "\n\n".join(context_parts)

    # Build prompt
    prompt = build_prompt(context, query)

    # Measure LLM latency
    start_time = time.perf_counter()

    try:
        _configure_gemini()
        settings = get_settings()
        model = genai.GenerativeModel(settings.GEMINI_MODEL)
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0.1,        # Low temperature for factual precision
                max_output_tokens=1024,
                top_p=0.95,
            ),
        )

        latency_ms = (time.perf_counter() - start_time) * 1000

        answer = response.text.strip()
        logger.info(
            f"Gemini response generated (latency={latency_ms:.1f}ms, "
            f"length={len(answer)} chars)"
        )

        return answer, latency_ms

    except Exception as e:
        latency_ms = (time.perf_counter() - start_time) * 1000
        logger.error(f"Gemini API error: {e} (latency={latency_ms:.1f}ms)")
        raise RuntimeError(f"Failed to generate answer from Gemini: {str(e)}") from e
