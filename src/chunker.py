from typing import List, Dict

def chunk_document(doc: Dict[str, str], chunk_size: int = 250, overlap: int = 40) -> List[Dict[str, str]]:
    text = doc["text"].strip()
    words = text.split()
    if len(words) <= chunk_size:
        return [{
            "chunk_id": f"{doc['id']}_0",
            "doc_id": doc["id"],
            "lang": doc.get("lang", "unknown"),
            "title": doc.get("title", ""),
            "text": text,
        }]

    chunks = []
    step = max(1, chunk_size - overlap)
    for idx, start in enumerate(range(0, len(words), step)):
        segment = " ".join(words[start:start + chunk_size])
        if segment:
            chunks.append({
                "chunk_id": f"{doc['id']}_{idx}",
                "doc_id": doc["id"],
                "lang": doc.get("lang", "unknown"),
                "title": doc.get("title", ""),
                "text": segment,
            })
        if start + chunk_size >= len(words):
            break
    return chunks
