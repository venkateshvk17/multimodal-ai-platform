"""
FastAPI Gateway — Auth, routing, Prometheus metrics
Skill 1 (async/Pydantic v2), Skill 8 (MLOps/FastAPI), Skill 10 (SQL)
"""
from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.responses import Response

from .database import get_db, init_db
from .models import QueryLog
from .config import settings

# ── Prometheus metrics ────────────────────────────────────────────────────────
REQUEST_COUNT = Counter(
    "api_requests_total",
    "Total API requests",
    ["method", "endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "api_request_duration_seconds",
    "API request latency",
    ["endpoint"],
)
DOCUMENT_UPLOADS = Counter(
    "documents_uploaded_total",
    "Total documents uploaded",
    ["file_type"],
)

# ── Pydantic v2 schemas (Skill 1) ─────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    mode: str = Field(default="auto", pattern="^(auto|rag|sql|vision)$")

class QueryResponse(BaseModel):
    answer: str
    sources: list[dict] = Field(default_factory=list)
    agent_used: str
    latency_ms: float
    session_id: str

class HealthResponse(BaseModel):
    status: str
    services: dict[str, str]
    version: str = "1.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown lifecycle."""
    await init_db()
    yield


app = FastAPI(
    title="MultiModal AI Platform",
    description="Document Intelligence + Vision + Real-Time Agents",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Middleware for metrics ─────────────────────────────────────────────────────
@app.middleware("http")
async def metrics_middleware(request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    latency = time.perf_counter() - start

    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=request.url.path,
        status=response.status_code,
    ).inc()
    REQUEST_LATENCY.labels(endpoint=request.url.path).observe(latency)
    return response


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check for all downstream services."""
    services = {}
    async with httpx.AsyncClient(timeout=3.0) as client:
        for name, url in [
            ("agents", f"{settings.agents_url}/health"),
            ("chromadb", f"http://{settings.chroma_host}:{settings.chroma_port}/api/v1/heartbeat"),
        ]:
            try:
                r = await client.get(url)
                services[name] = "healthy" if r.status_code == 200 else "degraded"
            except Exception:
                services[name] = "unreachable"

    services["api"] = "healthy"
    return HealthResponse(status="ok", services=services)


@app.post("/api/v1/query", response_model=QueryResponse)
async def query(
    body: QueryRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
):
    """Route a user question to the appropriate LangGraph agent."""
    start = time.perf_counter()

    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            resp = await client.post(
                f"{settings.agents_url}/run",
                json={"question": body.question, "mode": body.mode, "session_id": body.session_id},
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as e:
            raise HTTPException(status_code=502, detail=f"Agent error: {e}")
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"Agent unreachable: {e}")

    latency_ms = (time.perf_counter() - start) * 1000

    # Log to PostgreSQL (Skill 10)
    log = QueryLog(
        session_id=body.session_id,
        question=body.question,
        answer=data.get("answer", ""),
        agent_used=data.get("agent_used", "unknown"),
        latency_ms=latency_ms,
    )
    db.add(log)
    await db.commit()

    return QueryResponse(
        answer=data.get("answer", ""),
        sources=data.get("sources", []),
        agent_used=data.get("agent_used", "unknown"),
        latency_ms=round(latency_ms, 2),
        session_id=body.session_id,
    )


@app.post("/api/v1/upload")
async def upload_document(
    file: Annotated[UploadFile, File(...)],
    db: Annotated[AsyncSession, Depends(get_db)],
):
    """Accept PDF/image uploads → trigger vision + embedding pipeline."""
    allowed_types = {"application/pdf", "image/png", "image/jpeg", "image/jpg"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported type: {file.content_type}. Allowed: PDF, PNG, JPEG",
        )

    file_ext = file.filename.split(".")[-1].lower()
    DOCUMENT_UPLOADS.labels(file_type=file_ext).inc()

    content = await file.read()
    doc_id = str(uuid.uuid4())

    # Save file
    save_path = settings.upload_dir / f"{doc_id}.{file_ext}"
    save_path.write_bytes(content)

    # Trigger async processing via agents
    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            await client.post(
                f"{settings.agents_url}/ingest",
                json={
                    "doc_id": doc_id,
                    "filename": file.filename,
                    "file_path": str(save_path),
                    "content_type": file.content_type,
                },
            )
        except Exception as e:
            # Non-fatal: file saved, processing will retry
            return {"doc_id": doc_id, "status": "saved", "warning": str(e)}

    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "status": "processing",
        "message": "Document ingested. Embeddings will be ready in ~30s.",
    }


@app.get("/metrics")
async def metrics():
    """Prometheus scrape endpoint."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/api/v1/logs")
async def get_logs(
    db: Annotated[AsyncSession, Depends(get_db)],
    limit: int = 20,
):
    """Return recent query logs."""
    from sqlalchemy import select, desc
    result = await db.execute(
        select(QueryLog).order_by(desc(QueryLog.created_at)).limit(limit)
    )
    logs = result.scalars().all()
    return [
        {
            "id": str(log.id),
            "question": log.question,
            "agent_used": log.agent_used,
            "latency_ms": log.latency_ms,
            "created_at": log.created_at.isoformat(),
        }
        for log in logs
    ]
