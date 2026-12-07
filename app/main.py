"""FastAPI application for the RAG service."""

from fastapi import FastAPI

from app.models import QueryRequest, QueryResponse, RetrievedChunk
from app.retriever import Retriever

DOCUMENTS = [
    "The checkout service applies sales tax per region and rounds to cents.",
    "RAG pipelines retrieve relevant context before generating an answer.",
    "Docker images make build and test environments reproducible.",
    "Deterministic verifiers grade coding tasks by behavior, not style.",
    "Kubernetes schedules containerized workloads across a cluster.",
]

retriever = Retriever(DOCUMENTS)
app = FastAPI(title="RAG Pipeline", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    chunks = [
        RetrievedChunk(text=text, score=round(score, 4))
        for text, score in retriever.search(req.query, req.top_k)
    ]
    return QueryResponse(query=req.query, chunks=chunks, answer=_generate(req.query, chunks))


def _generate(query: str, chunks: list[RetrievedChunk]) -> str:
    """Ground an answer in the retrieved context.

    In production this calls an LLM (e.g. Azure OpenAI) with the context. Here
    it returns a deterministic, grounded response so the service runs without
    credentials.
    """
    if not chunks:
        return "No relevant context found."
    top = chunks[0].text
    return f"Grounded answer: {top}"
