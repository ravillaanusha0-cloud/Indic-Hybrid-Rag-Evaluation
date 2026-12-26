
from pydantic import BaseModel, Field


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    lang: str
    score: float


class RAGResponse(BaseModel):
    query: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    grounding_score: float = Field(ge=0.0, le=1.0)


def synthesize_answer(query, retrieved_items) -> RAGResponse:

    if not retrieved_items:
        return RAGResponse(
            query=query,
            answer="No relevant context found in the indexed documents.",
            citations=[],
            grounding_score=0.0,
        )

    citations = []

    for chunk, score in retrieved_items:
        citations.append(
            Citation(
                chunk_id=chunk["chunk_id"],
                doc_id=chunk["doc_id"],
                lang=chunk["lang"],
                score=score,
            )
        )

    top_chunk = retrieved_items[0][0]

    answer = (
        f"According to {top_chunk['title'] or top_chunk['doc_id']}: "
        f"{top_chunk['text']}"
    )

    # This is a retrieval-evidence indicator, not a verified
    # factual faithfulness score or LLM evaluation.
    grounding_score = min(
        1.0,
        round(len(citations) / 3, 2),
    )

    return RAGResponse(
        query=query,
        answer=answer,
        citations=citations,
        grounding_score=grounding_score,
    )
