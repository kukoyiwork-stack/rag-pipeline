"""Request/response models for the RAG service."""

from pydantic import BaseModel


class QueryRequest(BaseModel):
    query: str
    top_k: int = 3


class RetrievedChunk(BaseModel):
    text: str
    score: float


class QueryResponse(BaseModel):
    query: str
    chunks: list[RetrievedChunk]
    answer: str
