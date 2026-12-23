from fastapi import FastAPI
from pydantic import BaseModel
from .pipeline import ask

app = FastAPI(title="Enterprise Search RAG")


class Q(BaseModel):
    question: str
    mode: str = "hybrid"          # keyword | semantic | hybrid
    k: int = 5
    source_type: str | None = None  # slack | email | jira | confluence


@app.post("/ask")
def _ask(q: Q):
    return ask(q.question, q.mode, q.k, q.source_type)
