from typing import List
from pydantic import BaseModel, Field

class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    lang: str
    score: float

class RAGResponse(BaseModel):
    query: str
    answer: str
    citations: List[Citation] = Field(default_factory=list)
    faithfulness_score: float = Field(ge=0.0, le=1.0)

def synthesize_answer(query: str, retrieved_items) -> RAGResponse:
    if not retrieved_items:
        return RAGResponse(
            query=query,
            answer="No relevant context found in the indexed documents.",
            citations=[],
            faithfulness_score=0.0,
        )

    top_chunk, top_score = retrieved_items[0]
    citations = [
        Citation(
            chunk_id=c["chunk_id"],
            doc_id=c["doc_id"],
            lang=c["lang"],
            score=score,
        )
        for c, score in retrieved_items
    ]
    # Extractive grounded answer (swappable with open-weight LLM call in production)
    answer = f"Based on [{top_chunk['title']}]: {top_chunk['text']}"
    faithfulness = min(1.0, round(0.75 + top_score * 5.0, 2))
    return RAGResponse(
        query=query,
        answer=answer,
        citations=citations,
        faithfulness_score=faithfulness,
    )
