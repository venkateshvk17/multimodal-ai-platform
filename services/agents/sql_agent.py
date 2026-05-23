"""SQL Agent — PostgreSQL query generation (Skill 10, 9)."""
from __future__ import annotations
import logging
import os
import re

import sqlalchemy
from sqlalchemy import create_engine, text

logger = logging.getLogger(__name__)

# Sync engine for agent (LangGraph runs sync nodes)
_engine = None

def get_engine():
    global _engine
    if _engine is None:
        db_url = os.getenv(
            "DATABASE_URL",
            "postgresql://mmuser:mmpassword@postgres:5432/multimodal_db"
        ).replace("postgresql+asyncpg", "postgresql")
        _engine = create_engine(db_url, pool_pre_ping=True)
    return _engine


SAFE_QUERY_PATTERNS = [
    r"^SELECT\s",
    r"^WITH\s",
]

def is_safe_query(sql: str) -> bool:
    sql_upper = sql.strip().upper()
    return any(re.match(p, sql_upper) for p in SAFE_QUERY_PATTERNS)


def sql_agent_node(state: dict) -> dict:
    """Generate and execute a read-only SQL query based on the question."""
    question = state["question"].lower()

    # Map question keywords → safe SQL templates
    query_map = {
        ("how many", "document"): "SELECT COUNT(*) as total_documents FROM documents;",
        ("how many", "log"): "SELECT COUNT(*) as total_queries FROM query_logs;",
        ("recent", "query"): "SELECT question, agent_used, latency_ms, created_at FROM query_logs ORDER BY created_at DESC LIMIT 10;",
        ("average", "latency"): "SELECT AVG(latency_ms) as avg_latency_ms FROM query_logs;",
        ("list", "document"): "SELECT filename, content_type, status, created_at FROM documents ORDER BY created_at DESC LIMIT 20;",
    }

    sql = None
    for keywords, query in query_map.items():
        if all(k in question for k in keywords):
            sql = query
            break

    if not sql:
        sql = "SELECT COUNT(*) as total_queries, AVG(latency_ms) as avg_latency FROM query_logs;"

    try:
        engine = get_engine()
        with engine.connect() as conn:
            result = conn.execute(text(sql))
            rows = result.fetchall()
            cols = result.keys()
            formatted = _format_results(list(cols), rows)
        answer = f"**SQL Query:** `{sql}`\n\n**Results:**\n{formatted}"
    except Exception as e:
        logger.error(f"SQL agent error: {e}")
        answer = f"SQL query failed: {e}"

    return {
        **state,
        "sql_result": answer,
        "final_answer": answer,
        "sources": [{"type": "sql", "query": sql}],
        "agent_used": "sql",
    }


def _format_results(cols: list, rows: list) -> str:
    if not rows:
        return "No results found."
    header = " | ".join(cols)
    sep = "-" * len(header)
    body = "\n".join(" | ".join(str(v) for v in row) for row in rows[:20])
    return f"```\n{header}\n{sep}\n{body}\n```"
