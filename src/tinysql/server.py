"""FastAPI inference server for tinysql.

Run with::

    tinysql serve            # or: uvicorn tinysql.server:app --port 8000

POST /sql with::

    {"db_schema": "CREATE TABLE ...", "question": "How many ...?"}

returns::

    {"sql": "SELECT ..."}
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__

app = FastAPI(
    title="tinysql",
    version=__version__,
    description="A tiny Text-to-SQL fine-tune of Qwen2.5-Coder-1.5B.",
)


class SQLRequest(BaseModel):
    db_schema: str = Field(
        ...,
        description="CREATE TABLE statements describing the database.",
    )
    question: str = Field(..., description="Natural-language question about the schema.")


class SQLResponse(BaseModel):
    sql: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/sql", response_model=SQLResponse)
def sql(req: SQLRequest) -> SQLResponse:
    try:
        from .infer import quick_query  # lazy: import only on first request
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Inference backend unavailable: {exc}",
        ) from exc
    try:
        out = quick_query(schema=req.db_schema, question=req.question)
    except Exception as exc:  # pragma: no cover — surface model errors as 500
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return SQLResponse(sql=out)
