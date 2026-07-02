from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
from typing import Optional

from .legal_assistant import LegalRAGPipeline

app = FastAPI(title="LegalLens API")

pipeline = LegalRAGPipeline(project_root=Path(__file__).resolve().parent.parent)


class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 6
    rerank_top_k: Optional[int] = 4


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/query")
async def query(req: QueryRequest) -> dict:
    if not req.query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    try:
        result = pipeline.answer_query(req.query, top_k=req.top_k or 6, rerank_top_k=req.rerank_top_k or 4)
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/index")
async def index(rebuild: bool = False, batch_size: int = 256) -> dict:
    try:
        status = pipeline.index_documents(force_rebuild=rebuild, batch_size=batch_size)
        return {"status": "index_started", "details": status}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
