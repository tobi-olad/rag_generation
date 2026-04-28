"""
generator.py - Track A Text RAG
Assembles a grounded prompt from retrieved chunks and calls the UTSA Llama endpoint.
"""

import yaml
import requests
import json

with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)


def build_prompt(query: str, chunks: list[dict]) -> str:
    """
    Build the grounded context string inserted into the system message.
    Each chunk is numbered and cited by title + url.
    """
    context_parts = []
    for i, chunk in enumerate(chunks, start=1):
        title = chunk["metadata"].get("title", "Unknown")
        url = chunk["metadata"].get("url", "")
        source = chunk["metadata"].get("source", "")  # for Part 2 custom docs
        if source:
            cite = f"source: {source}"
        else:
            cite = f"title: {title}, url: {url}"
        context_parts.append(f"[{i}] {cite}\n    {chunk['document'][:600]}")

    context_block = "\n\n".join(context_parts)

    system_message = (
        "You are a helpful assistant. Answer ONLY using the provided context below. "
        "If the context does not contain the answer, say 'I do not know based on the provided context.' "
        "Cite your sources at the end of your answer using the format [1], [2], etc., "
        "referencing the numbered context entries by their title and URL."
    )

    user_message = (
        f"Context:\n\n{context_block}\n\n"
        f"Question: {query}\n\n"
        "Answer (cite sources using [1], [2], etc.):"
    )

    return system_message, user_message


def generate(query: str, chunks: list[dict]) -> str:
    """
    Call the UTSA Llama endpoint with the grounded prompt.
    Returns the generated answer string.
    """
    system_msg, user_msg = build_prompt(query, chunks)

    headers = {
        "Authorization": f"Bearer {cfg['LLAMA_API_KEY']}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": cfg["LLAMA_MODEL_NAME"],
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": 512,
        "temperature": 0.1,  # low temp for grounded, factual answers
    }

    response = requests.post(cfg["LLAMA_API_URL"], headers=headers, json=payload, timeout=60)
    response.raise_for_status()

    data = response.json()
    answer = data["choices"][0]["message"]["content"].strip()
    return answer


def rag(query: str, chunks: list[dict]) -> dict:
    """
    Full RAG call: given query + pre-retrieved chunks, return a result dict.
    Separates retrieval from generation so run scripts can log everything.
    """
    answer = generate(query, chunks)
    return {
        "query": query,
        "chunks": chunks,
        "answer": answer,
    }


if __name__ == "__main__":
    # Quick smoke test with a dummy chunk
    dummy_chunks = [
        {
            "id": "0",
            "document": "Machine learning is a branch of AI that allows systems to learn from data.",
            "metadata": {"title": "Machine learning", "url": "https://en.wikipedia.org/wiki/Machine_learning"},
            "score": 0.91,
        }
    ]
    result = rag("What is machine learning?", dummy_chunks)
    print(result["answer"])