"""
ingest_new_docs.py - Track A Text RAG
Embeds your 5 new .txt files and inserts them into a SECOND Chroma collection.
Run this before run_part2.py.
"""

import os
import glob
import yaml
import chromadb
from sentence_transformers import SentenceTransformer

with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

NEW_COLLECTION = "wiki_new"
DATA_DIR = "./data"


def main():
    txt_files = glob.glob(os.path.join(DATA_DIR, "*.txt"))
    if not txt_files:
        print(f"No .txt files found in {DATA_DIR}/. Please add your documents there.")
        return

    print(f"Found {len(txt_files)} documents: {[os.path.basename(f) for f in txt_files]}")

    model = SentenceTransformer(cfg["EMBEDDING_MODEL"])
    client = chromadb.PersistentClient(path=cfg["CHROMA_PATH"])

    # Fresh new-items collection
    try:
        client.delete_collection(NEW_COLLECTION)
    except Exception:
        pass
    col = client.create_collection(
        name=NEW_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )

    all_chunks, all_metas, all_ids = [], [], []
    for filepath in txt_files:
        fname = os.path.basename(filepath)
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read().strip()
        # Store the whole document as one entry
        all_chunks.append(text)
        all_metas.append({"source": fname, "title": fname.replace(".txt", ""), "url": ""})
        all_ids.append(fname)

    print(f"Total chunks to embed: {len(all_chunks)}")
    embeddings = model.encode(all_chunks, show_progress_bar=True).tolist()

    col.add(
        ids=all_ids,
        embeddings=embeddings,
        documents=all_chunks,
        metadatas=all_metas,
    )

    print(f"\nDone. New-items collection '{NEW_COLLECTION}' has {col.count()} chunks.")


if __name__ == "__main__":
    main()