"""
ingest_corpus.py - Track A Text RAG
Loads Simple English Wikipedia, embeds with all-MiniLM-L6-v2, and populates Chroma.
Run this ONCE before run_part1.py.

Strategy: avoid Cohere API keys by using the plain wikipedia dataset
(wikipedia/wikipedia, config 20231101.en) and embedding ourselves.
"""

import yaml
import chromadb
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

TARGET_SIZE = cfg["STARTER_SIZE"]   # default 5000
BATCH_SIZE = cfg["BATCH_SIZE"]             # default 500


def main():
    print(f"Loading Simple English Wikipedia (target: {TARGET_SIZE} articles)...")
    ds = load_dataset("wikimedia/wikipedia",  "20231101.en", split="train", streaming = True)

    print("Extracting articles (no chunking)...")
    passages = []
    for row in ds:
        passages.append({
            "text": row["text"].strip(),
            "title": row["title"],
            "url": row["url"],
        })
        if len(passages) >= TARGET_SIZE:
            break

    print(f"Collected {len(passages)} passages. Embedding...")

    model = SentenceTransformer(cfg["EMBEDDING_MODEL"])
    client = chromadb.PersistentClient(path=cfg["CHROMA_PATH"])

    # Fresh collection each ingest run
    try:
        client.delete_collection(cfg["COLLECTION_NAME"])
    except Exception:
        pass
    col = client.create_collection(
        name=cfg["COLLECTION_NAME"],
        metadata={"hnsw:space": "cosine"},
    )

    # Batch embed and insert
    for start in range(0, len(passages), BATCH_SIZE):
        batch = passages[start : start + BATCH_SIZE]
        texts = [p["text"] for p in batch]
        embeddings = model.encode(texts, show_progress_bar=False).tolist()

        col.add(
            ids=[str(start + i) for i in range(len(batch))],
            embeddings=embeddings,
            documents=texts,
            metadatas=[{"title": p["title"], "url": p["url"]} for p in batch],
        )
        print(f"  Inserted {start + len(batch)}/{len(passages)} passages")

    print(f"\nDone. Collection '{cfg['COLLECTION_NAME']}' has {col.count()} passages.")
    print(f"Chroma DB persisted at: {cfg['CHROMA_PATH']}")


if __name__ == "__main__":
    main()