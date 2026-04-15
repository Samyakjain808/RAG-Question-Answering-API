# 🧠 RAG Question Answering API

A production-ready **Retrieval-Augmented Generation (RAG)** API built with FastAPI, FAISS, Sentence Transformers, and Google Gemini. Upload documents, ask questions, and receive accurate, context-grounded answers.

---

## 📊 Architecture

```
┌──────────┐     ┌───────────────────────────────────────────────────────────────┐
│          │     │                      FastAPI Server                           │
│          │────▶│ POST /upload ──▶ Save File ──▶ Background Ingestion Worker    │
│          │     │                                      │                        │
│          │     │                              ┌───────▼────────┐               │
│   User   │     │                              │ Text Extraction│               │
│          │     │                              │ (pdfplumber/   │               │
│          │     │                              │  plain read)   │               │
│          │     │                              └───────┬────────┘               │
│          │     │                              ┌───────▼────────┐               │
│          │     │                              │ Token Chunking │               │
│          │     │                              │ (700 tok/100   │               │
│          │     │                              │  overlap)      │               │
│          │     │                              └───────┬────────┘               │
│          │     │                              ┌───────▼────────┐               │
│          │     │                              │  Embeddings    │               │
│          │     │                              │ (Sentence-     │               │
│          │     │                              │  Transformers) │               │
│          │     │                              └───────┬────────┘               │
│          │     │                              ┌───────▼────────┐               │
│          │     │                              │  FAISS Index   │               │
│          │     │                              │  (Persist)     │               │
│          │     │                              └────────────────┘               │
│          │     │                                                               │
│          │────▶│ POST /query ──▶ Embed Query ──▶ FAISS Search ──▶ Gemini ──▶  │
│          │◀────│                                                   Answer      │
└──────────┘     └───────────────────────────────────────────────────────────────┘
```

### Data Flow Summary
```
User → FastAPI → Upload API → Background Ingestion → FAISS
User → Query API → Retriever → Gemini API → Response
```

---

## 🚀 Setup Instructions

### 1. Prerequisites
- Python 3.10+
- A [Google Gemini API key](https://aistudio.google.com/app/apikey) (free tier available)

### 2. Clone & Install

```bash
# Clone the repository
git clone <your-repo-url>
cd rag_app

# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate
# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure Environment

```bash
# Copy example env file
cp .env.example .env

# Edit .env and add your Gemini API key
# GEMINI_API_KEY=your_actual_api_key_here
```

### 4. Run the Server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API is now available at `http://localhost:8000`. Visit `http://localhost:8000/docs` for interactive Swagger documentation.

---

## 📖 API Usage

### Upload a Document

```bash
# Upload a PDF
curl -X POST http://localhost:8000/upload \
  -F "file=@/path/to/document.pdf"

# Upload a TXT file
curl -X POST http://localhost:8000/upload \
  -F "file=@/path/to/notes.txt"
```

**Response (202 Accepted):**
```json
{
  "document_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "filename": "document.pdf",
  "status": "pending",
  "message": "Document 'document.pdf' uploaded successfully. Ingestion started in background.",
  "uploaded_at": "2026-04-14T18:30:00.000000"
}
```

### Check Ingestion Status

```bash
curl http://localhost:8000/upload/status/a1b2c3d4-e5f6-7890-abcd-ef1234567890
```

**Response:**
```json
{
  "document_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "filename": "document.pdf",
  "status": "completed",
  "chunks_created": 12,
  "error_message": null
}
```

### Ask a Question

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic of the document?", "top_k": 5}'
```

**Response:**
```json
{
  "answer": "The main topic of the document is...",
  "source_chunks": [
    {
      "chunk_id": 3,
      "text": "Relevant chunk text...",
      "similarity_score": 0.8542,
      "source_document": "document.pdf"
    }
  ],
  "metrics": {
    "retrieval_latency_ms": 12.45,
    "llm_latency_ms": 1023.67,
    "total_latency_ms": 1036.12,
    "chunks_retrieved": 5,
    "avg_similarity_score": 0.7834
  },
  "question": "What is the main topic of the document?"
}
```

### Health Check

```bash
curl http://localhost:8000/health
```

---

## 🧩 Chunking Strategy Explanation

### Why Token-Based Chunking?

We use **token-based splitting** (via `tiktoken`, cl100k_base encoding) instead of naive character splitting. This matters because:

1. **Model alignment**: LLMs operate on tokens, not characters. A 700-token chunk is predictable in how much context it provides to the model.
2. **Consistency**: "700 characters" can be 100 tokens or 250 tokens depending on content. Token-based chunking ensures uniform semantic density.
3. **Retrieval precision**: Consistently-sized chunks produce more comparable embeddings, improving similarity search quality.

### Why 700 Tokens?

| Chunk Size | Pros | Cons |
|-----------|------|------|
| 200 tokens | Precise retrieval | Fragmented context, loses big-picture meaning |
| 500 tokens | Good balance for short docs | May miss broader context in long documents |
| **700 tokens** | **Balances context completeness & retrieval precision** | **Optimal for most document types** |
| 1000+ tokens | Maximum context per chunk | Diluted relevance signal, embedding quality drops |

**700 tokens** is the sweet spot:
- Large enough to capture a complete thought, paragraph, or argument
- Small enough that the embedding meaningfully represents the chunk's specific content
- Leaves room for multiple chunks in the Gemini prompt without exceeding context limits

### Why 100 Token Overlap?

Overlap prevents **information loss at chunk boundaries**. Consider a sentence that spans the break between two chunks:

```
Chunk 1: "...the treaty was signed in 1945, which formally ended"
Chunk 2: "the conflict between the two nations. This led to..."
```

Without overlap, a query about "what ended the conflict" might miss the full answer. With 100-token overlap:

```
Chunk 1: "...the treaty was signed in 1945, which formally ended the conflict between the two nations."
Chunk 2: "which formally ended the conflict between the two nations. This led to..."
```

Both chunks now contain the complete sentence. The retriever can find the answer regardless of which chunk it surfaces.

**Why 100 specifically?**
- ~2-3 sentences on average, covering most cross-boundary spans
- ~14% overlap ratio (100/700) — low enough to avoid excessive redundancy
- Higher overlap (200+) wastes storage and creates near-duplicate embeddings

---

## ❌ Failure Case Analysis

### Simulated Failure: Multi-Chunk Answer Requirement

**Scenario:**  
A user asks: *"Compare the economic policies of countries A and B as described in the document."*

The relevant information is spread across **3 non-adjacent chunks**:
- Chunk 7: Describes Country A's trade policies
- Chunk 23: Describes Country B's fiscal policies
- Chunk 41: Contains a direct comparison table

**What happens:**  
With `top_k=5`, the retriever may find Chunks 7 and 23 (high similarity to the query) but **miss Chunk 41** because:
1. The comparison table uses different vocabulary than the question
2. The similarity score for Chunk 41 (0.28) falls below the threshold (0.30)
3. Other chunks about economics rank higher but aren't the comparison

**Result:**  
Gemini generates a partial answer based on Chunks 7 and 23, but misses the direct comparison from the table. The answer is technically grounded but **incomplete**.

### Root Causes

1. **Vocabulary mismatch**: The comparison table uses shorthand/abbreviations not in the query
2. **Semantic gap**: Dense tables embed differently than natural language questions
3. **Fixed chunk boundaries**: The table may be split across chunks, diluting its embedding

### Improvement Ideas

| Approach | Benefit | Trade-off |
|----------|---------|-----------|
| **Larger overlap (200 tokens)** | Captures more cross-boundary content | ~30% more storage and indexing time |
| **Reranking (cross-encoder)** | Rescores candidates with query-doc attention | Adds ~100-200ms latency per query |
| **Hybrid search (BM25 + vector)** | Catches keyword matches that embeddings miss | Requires additional BM25 index (e.g., Elasticsearch) |
| **Query decomposition** | Splits complex queries into sub-queries | Multiplies LLM calls; higher cost and latency |
| **Table-aware chunking** | Keeps tables intact as single chunks | Requires format detection in the ingestion pipeline |
| **Hierarchical indexing** | Summary embeddings → detail embeddings | Significant architecture complexity |

**Recommended first improvement:** Add a **BM25 hybrid search** (using `rank_bm25` library) to combine with vector similarity. This catches vocabulary-mismatch cases with minimal complexity overhead.

---

## 📊 Metrics Explanation

The API tracks and returns performance metrics with every query response:

| Metric | What It Measures | Why It Matters |
|--------|-----------------|----------------|
| `retrieval_latency_ms` | Time to embed query + search FAISS | Indicates vector store scaling needs |
| `llm_latency_ms` | Gemini API response time | Dominated by network + model inference |
| `total_latency_ms` | End-to-end request time | User-facing SLA metric |
| `chunks_retrieved` | Number of chunks returned | Helps tune `top_k` parameter |
| `avg_similarity_score` | Mean cosine similarity of results | Indicates retrieval quality; low scores suggest poor matches |

### Logging

- **Console**: All metrics are logged to stdout with structured formatting
- **File**: Optionally logged to `data/app.log` (configurable via `LOG_FILE` env var)
- **Per-request**: Every query response includes a `metrics` object for client-side monitoring

### Interpreting Similarity Scores

| Score Range | Interpretation |
|-------------|---------------|
| 0.8 - 1.0 | Excellent match — high confidence in relevance |
| 0.6 - 0.8 | Good match — likely relevant |
| 0.4 - 0.6 | Moderate match — may contain useful context |
| 0.3 - 0.4 | Weak match — borderline relevance (at threshold) |
| < 0.3 | Filtered out — below similarity threshold |

---

## 🤖 Why Gemini?

1. **Free tier**: Google's Gemini API offers a generous free tier (15 RPM, 1M tokens/day for Flash), making it ideal for development and prototyping
2. **Performance**: Gemini 2.0 Flash offers competitive quality with GPT-3.5-turbo for grounded QA tasks
3. **Instruction following**: Strong adherence to "answer only from context" prompts, reducing hallucination
4. **Speed**: Flash model provides fast inference (~1-2s for typical RAG queries)
5. **No infrastructure**: No self-hosted LLM needed, reducing operational complexity

### Prompt Design

The system uses a **strict anti-hallucination prompt**:
```
Answer ONLY from the provided context.
If the answer is not in the context, say "I don't know based on the provided documents."
Do not add information, opinions, or explanations beyond what the context states.
```

Combined with `temperature=0.1` for maximum factual precision.

---

## 🔄 How to Extend to Pinecone

To migrate from local FAISS to managed Pinecone:

### 1. Install Pinecone
```bash
pip install pinecone-client
```

### 2. Replace `vector_store.py`

```python
import pinecone

# Initialize Pinecone
pc = pinecone.Pinecone(api_key="YOUR_PINECONE_API_KEY")

# Create or connect to index
index = pc.Index("rag-documents")

# Add vectors (replace FAISS add)
index.upsert(
    vectors=[
        {"id": f"chunk_{i}", "values": embedding.tolist(), "metadata": metadata}
        for i, (embedding, metadata) in enumerate(zip(embeddings, chunks))
    ]
)

# Search (replace FAISS search)
results = index.query(
    vector=query_embedding.tolist(),
    top_k=5,
    include_metadata=True,
)
```

### 3. Benefits of Pinecone
- **Managed scaling**: No index size limits, auto-scaling
- **Metadata filtering**: Filter by document, date, category during search
- **Multi-tenancy**: Namespace isolation for different users/projects
- **Real-time updates**: No need to rebuild the entire index

### 4. Trade-offs
- **Cost**: Pinecone charges per vector stored and per query
- **Latency**: Network roundtrip adds ~20-50ms vs local FAISS (~1-5ms)
- **Dependency**: Requires internet connectivity and vendor availability

---

## 🚦 Rate Limiting

The API enforces **5 requests per minute per IP** on the `/query` endpoint using [SlowAPI](https://github.com/laurentS/slowapi).

When the limit is exceeded, the API returns:
```json
{
  "error": "Rate limit exceeded",
  "detail": "You have exceeded the rate limit of 5/minute. Please try again later.",
  "retry_after": "..."
}
```

Configure via the `RATE_LIMIT` environment variable (default: `"5/minute"`).

---

## 🧪 Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with output
pytest tests/ -v -s

# Run specific test class
pytest tests/test_rag.py::TestChunking -v
```

---

## 📁 Project Structure

```
rag_app/
├── app/
│   ├── main.py                 # FastAPI application entry point
│   ├── api/
│   │   ├── upload.py           # POST /upload endpoint
│   │   └── query.py            # POST /query endpoint
│   ├── core/
│   │   ├── config.py           # Pydantic Settings configuration
│   │   └── rate_limit.py       # SlowAPI rate limiting
│   ├── services/
│   │   ├── embedding.py        # SentenceTransformer embedding service
│   │   ├── retriever.py        # FAISS search + scoring
│   │   ├── generator.py        # Gemini integration + prompt design
│   │   └── chunking.py         # Token-based text splitting
│   ├── db/
│   │   └── vector_store.py     # FAISS index management + persistence
│   ├── workers/
│   │   └── ingestion.py        # Background document processing pipeline
│   └── models/
│       └── schemas.py          # Pydantic request/response models
├── data/                       # Uploaded files + FAISS index (gitignored)
├── tests/
│   └── test_rag.py             # Comprehensive test suite
├── requirements.txt
├── .env.example
└── README.md
```

---

## ⚠️ Design Constraints

1. **No LangChain**: This system is built from scratch using only the specific libraries needed. Every component is transparent and explainable — no hidden chain abstractions.
2. **Local-first embeddings**: Sentence Transformers run entirely on your machine. No data leaves your infrastructure for embeddings.
3. **Stateless API**: The server is stateless — all state lives in the FAISS index on disk. Easy to horizontally scale behind a load balancer.

---

## 🎁 Bonus Features Included

- **Caching**: The embedding model is cached after first load (via `@lru_cache`)
- **Document metadata**: Each chunk tracks its source document, index, and token count
- **Structured logging**: Console + file logging with consistent formatting
- **CORS enabled**: Ready for frontend integration
- **Health endpoint**: Monitor index size and application status
- **Swagger docs**: Interactive API documentation at `/docs`

---

## 📜 License

MIT License — use freely for production, learning, or interviews.
