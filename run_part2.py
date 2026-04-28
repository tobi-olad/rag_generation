"""
run_part2.py - Track A Text RAG
Runs:
  - 5 targeted queries against the new custom documents
  - 5 cross-corpus queries that may pull from both collections
Requires: ingest_corpus.py AND ingest_new_docs.py to have been run first.
"""

import csv
import json
from retriever import retrieve
from generator import generate

STARTER_COLLECTION = "wiki"        # from ingest_corpus.py
NEW_COLLECTION = "wiki_new"        # from ingest_new_docs.py

# ── 5 targeted queries (should hit your custom .txt files) ────────────────────
TARGETED_QUERIES = [
    "What are the major milestones in the history of artificial intelligence?",
    "How did the FIFA World Cup originate and who has won the most titles?",
    "What is the Big Bang theory and what evidence supports it?",
    "Who was Genghis Khan and how large was the Mongol Empire?",
    "What is CRISPR and how is it used in genetic engineering?",
]

# ── 5 cross-corpus queries (may pull from either collection) ──────────────────
CROSS_QUERIES = [
    "What is the relationship between neural networks and the human brain?",
    "How has technology changed the way professional sports are played?",
    "What role did science play during World War II?",
    "How did ancient Greek civilization influence modern democracy and science?",
    "What is climate change and what are its main causes?",
]


def determine_corpus(chunks: list[dict]) -> str:
    """Label whether retrieved chunks came from starter, new, or both."""
    has_starter = any("url" in c["metadata"] and c["metadata"]["url"] for c in chunks)
    has_new = any("source" in c["metadata"] and c["metadata"]["source"] for c in chunks)
    if has_starter and has_new:
        return "Both"
    elif has_new:
        return "New Items"
    else:
        return "Starter"


def is_grounded(answer: str, chunks: list[dict]) -> str:
    answer_lower = answer.lower()
    for chunk in chunks:
        words = chunk["document"].lower().split()
        content_words = [w for w in words if len(w) > 4]
        matches = sum(1 for w in content_words[:30] if w in answer_lower)
        if matches >= 3:
            return "Yes"
    return "No"


def run_queries(queries, label, cross_corpus=False):
    rows = []
    for qid, query in enumerate(queries, start=1):
        print(f"\n  [{qid}/{len(queries)}] {query}")

        if cross_corpus:
            # Query BOTH collections and merge, re-rank by score
            chunks_starter = retrieve(query, collection_name=STARTER_COLLECTION)
            chunks_new = retrieve(query, collection_name=NEW_COLLECTION)
            all_chunks = sorted(chunks_starter + chunks_new, key=lambda x: x["score"], reverse=True)[:4]
            corpus_label = determine_corpus(all_chunks)
        else:
            all_chunks = retrieve(query, collection_name=NEW_COLLECTION)
            corpus_label = "New Items"

        answer = generate(query, all_chunks)
        grounded = is_grounded(answer, all_chunks)

        sources = []
        for c in all_chunks:
            title = c["metadata"].get("title") or c["metadata"].get("source", "N/A")
            url = c["metadata"].get("url", "") or c["metadata"].get("source", "")
            sources.append(f"{title} | {url} | score={c['score']:.4f}")

        answer_preview = ". ".join(answer.split(". ")[:2])

        rows.append({
            "query_id": f"{label}_{qid}",
            "type": label,
            "query": query,
            "corpus_retrieved_from": corpus_label,
            "top_k_sources": " ;; ".join(sources),
            "similarity_scores": ", ".join(str(c["score"]) for c in all_chunks),
            "answer_preview": answer_preview,
            "grounded": grounded,
        })

        print(f"    Corpus: {corpus_label} | Grounded: {grounded}")
        print(f"    Top source: {sources[0][:80]}...")

    return rows


def main():
    print("=" * 70)
    print("PART 2: New Items + Cross-Corpus Queries")
    print("=" * 70)

    print("\n--- Targeted Queries (New Items) ---")
    targeted_rows = run_queries(TARGETED_QUERIES, label="Targeted", cross_corpus=False)

    print("\n--- Cross-Corpus Queries ---")
    cross_rows = run_queries(CROSS_QUERIES, label="CrossCorpus", cross_corpus=True)

    all_rows = targeted_rows + cross_rows

    with open("results_part2.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)

    with open("results_part2.json", "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)

    print("\n" + "=" * 70)
    print("RESULTS TABLE - Part 2")
    print("=" * 70)
    print(f"{'QID':<18} {'Type':<13} {'Corpus':<12} {'Grounded':<9} {'Top Score'}")
    print("-" * 70)
    for row in all_rows:
        top_score = row["similarity_scores"].split(",")[0]
        print(f"{row['query_id']:<18} {row['type']:<13} {row['corpus_retrieved_from']:<12} {row['grounded']:<9} {top_score}")

    print(f"\nFull results saved to results_part2.csv and results_part2.json")


if __name__ == "__main__":
    main()