"""FastAPI backend for GSK Pharmacovigilance & Drug Safety monitoring."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from app.config import GEMINI_API_KEY, GEMINI_MODEL, KNOWLEDGE_MD_PATH
from app.db import get_drug_detail, init_db, list_drugs
from app.ingest import sync_portfolio, sync_single_drug, update_knowledge_markdown
from app.rag_chat import generate_safety_answer


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="GSK Pharmacovigilance & Drug Safety API",
    version="1.0.0",
    lifespan=lifespan,
)


class SyncRequest(BaseModel):
    brand_name: str | None = Field(default=None, description="Optional single GSK brand name to sync")
    generic_name: str = Field(default="", description="Optional generic name")
    therapeutic_area: str = Field(default="Custom Lookup", description="Therapeutic area label")


class ChatTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    drug_id: int | None = None
    history: list[ChatTurn] = Field(default_factory=list)
    api_key: str | None = None
    model: str | None = None


@app.get("/health")
def health() -> dict[str, Any]:
    drugs = list_drugs()
    return {
        "status": "ok",
        "drugs_count": len(drugs),
        "gemini_configured": bool(GEMINI_API_KEY),
        "default_model": GEMINI_MODEL,
    }


@app.get("/drugs")
def get_drugs(
    therapeutic_area: str | None = Query(default=None),
    safety_signal: str | None = Query(default=None),
    q: str | None = Query(default=None),
) -> list[dict[str, Any]]:
    return list_drugs(therapeutic_area=therapeutic_area, safety_signal=safety_signal, query=q)


@app.get("/drugs/{drug_id}")
def get_drug(drug_id: int) -> dict[str, Any]:
    detail = get_drug_detail(drug_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Drug not found")
    return detail


@app.post("/sync")
async def trigger_sync(payload: SyncRequest | None = None) -> dict[str, Any]:
    init_db()
    if payload and payload.brand_name:
        async with httpx.AsyncClient(headers={"User-Agent": "GSK-Safety-Monitor/1.0"}) as client:
            result = await sync_single_drug(
                client,
                brand_name=payload.brand_name,
                generic_name=payload.generic_name,
                therapeutic_area=payload.therapeutic_area,
            )
        update_knowledge_markdown()
        return {"mode": "single", "synced": [result]}

    results = await sync_portfolio()
    return {"mode": "portfolio", "count": len(results), "synced": results}


@app.post("/chat")
def chat(payload: ChatRequest) -> dict[str, Any]:
    return generate_safety_answer(
        message=payload.message,
        drug_id=payload.drug_id,
        history=[t.model_dump() for t in payload.history],
        api_key_override=payload.api_key,
        model_override=payload.model,
    )


@app.get("/knowledge")
def get_knowledge() -> dict[str, str]:
    content = KNOWLEDGE_MD_PATH.read_text(encoding="utf-8") if KNOWLEDGE_MD_PATH.exists() else ""
    return {"path": str(KNOWLEDGE_MD_PATH), "content": content}
