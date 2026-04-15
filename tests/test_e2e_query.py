"""Full E2E test with delays between queries for Gemini free tier rate limits."""
import requests
import json
import time

BASE = "http://localhost:8000"

questions = [
    "What are the three types of machine learning?",
    "What is the Transformer architecture and when was it introduced?",
    "How do you evaluate a classification model?",
    "What is overfitting and how can it be prevented?",
    "What is quantum computing?",  # Not in doc — should say "I don't know"
]

for i, q in enumerate(questions):
    if i > 0:
        print("\n--- Waiting 5s to respect rate limits ---")
        time.sleep(5)

    print(f"\n{'='*70}")
    print(f"Q{i+1}: {q}")
    print("="*70)

    r = requests.post(f"{BASE}/query", json={"question": q, "top_k": 5})

    if r.status_code != 200:
        err = r.json().get("detail", r.text)[:200]
        print(f"ERROR {r.status_code}: {err}")
        continue

    resp = r.json()
    print(f"\nA: {resp['answer']}")
    m = resp["metrics"]
    print(f"\n  Metrics: retrieval={m['retrieval_latency_ms']:.1f}ms | llm={m['llm_latency_ms']:.1f}ms | total={m['total_latency_ms']:.1f}ms")
    print(f"           chunks={m['chunks_retrieved']} | avg_sim={m['avg_similarity_score']:.4f}")

    if resp["source_chunks"]:
        print(f"\n  Sources:")
        for c in resp["source_chunks"]:
            print(f"    [{c['similarity_score']:.4f}] {c['source_document']}: {c['text'][:80]}...")

print("\n\n=== ALL QUERIES COMPLETE ===")
