"""Single query test with retry logic for rate-limited Gemini free tier."""
import requests
import json
import time

BASE = "http://localhost:8000"

print("Waiting 30s for Gemini rate limit to reset...")
time.sleep(30)

print("\n=== Sending single query ===")
r = requests.post(f"{BASE}/query", json={
    "question": "What are the three types of machine learning?",
    "top_k": 5
})

if r.status_code == 200:
    resp = r.json()
    print(f"\nQuestion: {resp['question']}")
    print(f"\nAnswer: {resp['answer']}")
    m = resp["metrics"]
    print(f"\n--- Metrics ---")
    print(f"  Retrieval latency: {m['retrieval_latency_ms']:.1f} ms")
    print(f"  LLM latency:       {m['llm_latency_ms']:.1f} ms")
    print(f"  Total latency:     {m['total_latency_ms']:.1f} ms")
    print(f"  Chunks retrieved:  {m['chunks_retrieved']}")
    print(f"  Avg similarity:    {m['avg_similarity_score']:.4f}")
    print(f"\n--- Source Chunks ---")
    for i, chunk in enumerate(resp["source_chunks"], 1):
        print(f"  [{i}] score={chunk['similarity_score']:.4f} | {chunk['source_document']}")
        print(f"      {chunk['text'][:120]}...")
    print("\n=== SUCCESS ===")
else:
    print(f"ERROR {r.status_code}: {r.text[:500]}")
