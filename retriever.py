"""
retriever.py - Track A Text RAG
Embeds a query with all-MiniLM-L6-v2 and returns top-k chunks from Chroma.
"""

import yaml
import chromadb
from sentence_transformers import SentenceTransformer

# ── Load config ────────────────────────────────────────────────────────────────
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

_model = None
_collection = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(cfg["EMBEDDING_MODEL"])
    return _model


def _get_collection(collection_name: str | None = None) -> chromadb.Collection:
    global _collection
    name = collection_name or cfg["COLLECTION_NAME"]
    if _collection is None or _collection.name != name:
        client = chromadb.PersistentClient(path=cfg["CHROMA_PATH"])
        _collection = client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def retrieve(
    query: str,
    top_k: int | None = None,
    collection_name: str | None = None,
) -> list[dict]:
    """
    Embed `query` and return the top-k chunks from the specified collection.

    Returns a list of dicts, each with:
        - document  : str   passage text
        - metadata  : dict  title, url (and/or source for Part 2 items)
        - score     : float cosine similarity (0-1, higher is more similar)
        - id        : str
    """
    k = top_k or cfg["TOP_K"]
    model = _get_model()
    collection = _get_collection(collection_name)

    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist, cid in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
        results["ids"][0],
    ):
        # Chroma cosine distance = 1 - similarity
        similarity = round(1 - dist, 4)
        chunks.append(
            {
                "id": cid,
                "document": doc,
                "metadata": meta,
                "score": similarity,
            }
        )

    return chunks


if __name__ == "__main__":
    results = retrieve("What is machine learning?")
    for r in results:
        print(f"[{r['score']:.4f}] {r['metadata'].get('title', 'N/A')}")
        print(f"  {r['document'][:120]}...")
        print()