"""
run_part1.py - Track A Text RAG
Runs 10 baseline queries against the starter Wikipedia corpus and prints a results table.
Requires: ingest_corpus.py to have been run first.
"""

import csv
import json
from retriever import retrieve
from generator import generate

# ── 10 diverse queries spanning AI, science, history, sports ──────────────────
QUERIES = [
    "What is machine learning and how does it work?",
    "Who was Albert Einstein and what did he discover?",
    "How does photosynthesis work in plants?",
    "What caused World War I?",
    "Who was Nikola Tesla and what are his inventions?",
    "What is the solar system and how many planets does it have?",
    "What is the history of the Olympic Games?",
    "How does the human immune system fight infections?",
    "What is democracy and how did it originate?",
    "What is the theory of evolution by natural selection?",
]


def is_grounded(answer: str, chunks: list[dict]) -> str:
    """
    Rough heuristic: check if the answer references content that appears
    in the retrieved chunks. Returns 'Yes' or 'No'.
    """
    answer_lower = answer.lower()
    for chunk in chunks:
        words = chunk["document"].lower().split()
        # Check if at least 5 content words from the chunk appear in the answer
        content_words = [w for w in words if len(w) > 4]
        matches = sum(1 for w in content_words[:30] if w in answer_lower)
        if matches >= 3:
            return "Yes"
    return "No"


def run():
    print("=" * 70)
    print("PART 1: Baseline Queries Against Starter Corpus")
    print("=" * 70)

    rows = []

    for qid, query in enumerate(QUERIES, start=1):
        print(f"\n[{qid}/10] Query: {query}")
        chunks = retrieve(query)
        answer = generate(query, chunks)

        grounded = is_grounded(answer, chunks)

        # Format top-k sources
        sources = []
        for c in chunks:
            title = c["metadata"].get("title", "N/A")
            url = c["metadata"].get("url", "N/A")
            sources.append(f"{title} | {url} | score={c['score']:.4f}")

        answer_preview = ". ".join(answer.split(". ")[:2])  # first 2 sentences

        rows.append({
            "query_id": qid,
            "query": query,
            "top_k_sources": " ;; ".join(sources),
            "similarity_scores": ", ".join(str(c["score"]) for c in chunks),
            "answer_preview": answer_preview,
            "grounded": grounded,
        })

        print(f"  Sources: {sources[0][:80]}...")
        print(f"  Answer preview: {answer_preview[:120]}...")
        print(f"  Grounded: {grounded}")

    # ── Save results ──────────────────────────────────────────────────────────
    with open("results_part1.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    with open("results_part1.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    print("\n" + "=" * 70)
    print("RESULTS TABLE - Part 1")
    print("=" * 70)
    print(f"{'QID':<4} {'Query':<45} {'Grounded':<9} {'Top Score':<10}")
    print("-" * 70)
    for row in rows:
        top_score = row["similarity_scores"].split(",")[0]
        print(f"{row['query_id']:<4} {row['query'][:44]:<45} {row['grounded']:<9} {top_score:<10}")

    print(f"\nFull results saved to results_part1.csv and results_part1.json")


if __name__ == "__main__":
    run()