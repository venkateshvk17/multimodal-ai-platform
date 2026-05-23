"""
LangGraph Multi-Agent System (Skill 9)
Router → RAG agent | SQL agent | CV agent
Uses free local models via sentence-transformers + ChromaDB
"""
from __future__ import annotations

import asyncio
import logging
from typing import Annotated, Any, TypedDict

from fastapi import FastAPI
from langgraph.graph import END, StateGraph
from pydantic import BaseModel

from .rag_agent import rag_agent_node
from .sql_agent import sql_agent_node
from .cv_agent import cv_agent_node
from .router import router_node
from .ingest import ingest_document

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="LangGraph Agents Service", version="1.0.0")


# ── Agent State (TypedDict for LangGraph) ─────────────────────────────────────
class AgentState(TypedDict):
    question: str
    mode: str
    session_id: str
    route: str            # "rag" | "sql" | "vision"
    rag_result: str
    sql_result: str
    cv_result: str
    final_answer: str
    sources: list[dict]
    agent_used: str


# ── Build the LangGraph state machine ─────────────────────────────────────────
def build_graph() -> Any:
    graph = StateGraph(AgentState)

    # Nodes
    graph.add_node("router", router_node)
    graph.add_node("rag_agent", rag_agent_node)
    graph.add_node("sql_agent", sql_agent_node)
    graph.add_node("cv_agent", cv_agent_node)

    # Edges: router decides next node
    graph.set_entry_point("router")
    graph.add_conditional_edges(
        "router",
        lambda state: state["route"],
        {
            "rag": "rag_agent",
            "sql": "sql_agent",
            "vision": "cv_agent",
        },
    )

    graph.add_edge("rag_agent", END)
    graph.add_edge("sql_agent", END)
    graph.add_edge("cv_agent", END)

    return graph.compile()


agent_graph = build_graph()


# ── Pydantic schemas ──────────────────────────────────────────────────────────
class RunRequest(BaseModel):
    question: str
    mode: str = "auto"
    session_id: str = "default"

class IngestRequest(BaseModel):
    doc_id: str
    filename: str
    file_path: str
    content_type: str


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "healthy", "service": "agents"}


@app.post("/run")
async def run_agent(req: RunRequest):
    """Execute the multi-agent graph for a user question."""
    initial_state: AgentState = {
        "question": req.question,
        "mode": req.mode,
        "session_id": req.session_id,
        "route": "",
        "rag_result": "",
        "sql_result": "",
        "cv_result": "",
        "final_answer": "",
        "sources": [],
        "agent_used": "",
    }

    try:
        result = await asyncio.get_event_loop().run_in_executor(
            None, lambda: agent_graph.invoke(initial_state)
        )
        return {
            "answer": result["final_answer"],
            "sources": result.get("sources", []),
            "agent_used": result.get("agent_used", "unknown"),
        }
    except Exception as e:
        logger.error(f"Agent graph error: {e}")
        return {"answer": f"Error: {e}", "sources": [], "agent_used": "error"}


@app.post("/ingest")
async def ingest(req: IngestRequest):
    """Ingest a document: vision extraction → embedding → ChromaDB."""
    asyncio.create_task(
        ingest_document(req.doc_id, req.filename, req.file_path, req.content_type)
    )
    return {"status": "ingestion_started", "doc_id": req.doc_id}
