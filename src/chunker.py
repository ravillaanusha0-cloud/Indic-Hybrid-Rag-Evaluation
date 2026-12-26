
from typing import Any


def chunk_document(
    doc: dict[str, Any],
    chunk_size: int = 180,
    overlap: int = 30,
) -> list[dict[str, str]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size - 1")

    doc_id = str(doc.get("id", "")).strip()
    text = str(doc.get("text", "")).strip()

    if not doc_id:
        raise ValueError("Document must have a non-empty id")

    if not text:
        raise ValueError("Document text cannot be empty")

    words = text.split()
    step = chunk_size - overlap
    chunks = []

    for index, start in enumerate(range(0, len(words), step)):
        segment = " ".join(words[start:start + chunk_size])

        if not segment:
            continue

        chunks.append({
            "chunk_id": f"{doc_id}_{index}",
            "doc_id": doc_id,
            "lang": str(doc.get("lang", "unknown")),
            "title": str(doc.get("title", "")),
            "text": segment,
        })

        if start + chunk_size >= len(words):
            break

    return chunks

