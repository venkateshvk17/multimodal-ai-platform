"""
Streamlit UI — MultiModal AI Platform (Skill 1, 8)
Chat interface + document upload + query logs
"""
import io
import time
from pathlib import Path

import httpx
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MultiModal AI Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = "http://api:8000"

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0f1117; }
    .main-header {
        background: linear-gradient(135deg, #1a1f2e, #2d3561);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        border: 1px solid #3d4a6b;
    }
    .metric-card {
        background: #1a1f2e;
        border: 1px solid #2d3561;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .source-card {
        background: #1e2235;
        border-left: 3px solid #4f8ef7;
        padding: 0.75rem;
        border-radius: 4px;
        margin: 0.5rem 0;
        font-size: 0.85rem;
    }
    .agent-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: bold;
    }
    .agent-rag { background: #1a4731; color: #4ade80; }
    .agent-sql { background: #1e3a5f; color: #60a5fa; }
    .agent-vision { background: #3b1f47; color: #c084fc; }
</style>
""", unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1 style="color:#fff; margin:0;">🧠 MultiModal AI Platform</h1>
    <p style="color:#94a3b8; margin:0.5rem 0 0;">
        Document Intelligence + Vision + Real-Time Agents — powered by LangGraph + ChromaDB
    </p>
</div>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    agent_mode = st.selectbox(
        "Agent Mode",
        ["auto", "rag", "sql", "vision"],
        help="auto = smart routing; others force a specific agent",
    )

    st.divider()
    st.header("📄 Upload Document")
    uploaded = st.file_uploader(
        "PDF or Image",
        type=["pdf", "png", "jpg", "jpeg"],
        help="Upload documents to add to the knowledge base",
    )

    if uploaded and st.button("📤 Ingest Document", type="primary"):
        with st.spinner("Uploading and processing..."):
            try:
                resp = httpx.post(
                    f"{API_URL}/api/v1/upload",
                    files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                    timeout=60.0,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    st.success(f"✅ {data['message']}")
                    st.code(f"Doc ID: {data['doc_id']}", language="text")
                else:
                    st.error(f"Upload failed: {resp.text}")
            except Exception as e:
                st.error(f"Connection error: {e}")

    st.divider()

    # Health check
    st.header("🏥 Service Health")
    if st.button("Check Health"):
        try:
            resp = httpx.get(f"{API_URL}/health", timeout=5.0)
            if resp.status_code == 200:
                data = resp.json()
                for svc, status in data["services"].items():
                    icon = "✅" if status == "healthy" else "⚠️" if status == "degraded" else "❌"
                    st.write(f"{icon} {svc}: {status}")
        except Exception as e:
            st.error(f"API unreachable: {e}")

    st.divider()
    st.caption("Built by [venkateshvk17](https://github.com/venkateshvk17)")
    st.caption("Stack: FastAPI · LangGraph · ChromaDB · YOLOv8 · sentence-transformers")


# ── Main chat area ────────────────────────────────────────────────────────────
tabs = st.tabs(["💬 Chat", "📊 Query Logs", "🔍 Search", "ℹ️ Architecture"])

with tabs[0]:
    # Chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_id" not in st.session_state:
        import uuid
        st.session_state.session_id = str(uuid.uuid4())

    # Display history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("metadata"):
                m = msg["metadata"]
                cols = st.columns(3)
                cols[0].metric("Agent", m.get("agent_used", "-"))
                cols[1].metric("Latency", f"{m.get('latency_ms', 0):.0f}ms")
                cols[2].metric("Sources", len(m.get("sources", [])))

                if m.get("sources"):
                    with st.expander("📚 Sources"):
                        for src in m["sources"]:
                            st.markdown(f"""
                            <div class="source-card">
                            <b>{src.get('filename', 'unknown')}</b> (page {src.get('page', 0)}) — 
                            similarity: {src.get('similarity', 0):.3f}<br/>
                            {src.get('content', '')[:200]}...
                            </div>
                            """, unsafe_allow_html=True)

    # Input
    if question := st.chat_input("Ask anything about your documents..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    resp = httpx.post(
                        f"{API_URL}/api/v1/query",
                        json={
                            "question": question,
                            "mode": agent_mode,
                            "session_id": st.session_state.session_id,
                        },
                        timeout=60.0,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        answer = data["answer"]
                        st.markdown(answer)

                        cols = st.columns(3)
                        cols[0].metric("Agent", data["agent_used"])
                        cols[1].metric("Latency", f"{data['latency_ms']:.0f}ms")
                        cols[2].metric("Sources", len(data.get("sources", [])))

                        if data.get("sources"):
                            with st.expander("📚 Sources"):
                                for src in data["sources"]:
                                    st.markdown(f"""
                                    <div class="source-card">
                                    <b>{src.get('filename', 'unknown')}</b> — 
                                    similarity: {src.get('similarity', 0):.3f}<br/>
                                    {src.get('content', '')[:200]}
                                    </div>
                                    """, unsafe_allow_html=True)

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "metadata": data,
                        })
                    else:
                        st.error(f"API error: {resp.text}")
                except Exception as e:
                    st.error(f"Connection failed: {e}\n\nIs the API running? (`docker-compose up`)")


with tabs[1]:
    st.header("📊 Recent Query Logs")
    if st.button("🔄 Refresh"):
        try:
            resp = httpx.get(f"{API_URL}/api/v1/logs", timeout=10.0)
            if resp.status_code == 200:
                logs = resp.json()
                if logs:
                    import pandas as pd
                    df = pd.DataFrame(logs)
                    st.dataframe(df, use_container_width=True)
                else:
                    st.info("No queries yet. Start chatting!")
        except Exception as e:
            st.error(f"Could not fetch logs: {e}")


with tabs[2]:
    st.header("🔍 Semantic Search")
    query = st.text_input("Search query", placeholder="e.g. machine learning techniques")
    top_k = st.slider("Results", 1, 10, 5)

    if st.button("Search") and query:
        try:
            resp = httpx.post(
                "http://embeddings:8004/search",
                json={"query": query, "top_k": top_k},
                timeout=15.0,
            )
            if resp.status_code == 200:
                results = resp.json().get("results", [])
                for i, r in enumerate(results, 1):
                    with st.expander(f"#{i} — {r['metadata'].get('filename','?')} (sim={r['similarity']})"):
                        st.write(r["text"])
        except Exception as e:
            st.error(f"Search failed: {e}")


with tabs[3]:
    st.header("🏗️ System Architecture")
    st.markdown("""
    ```
    ┌──────────────┐    ┌─────────────────┐    ┌──────────────────┐
    │  Streamlit   │───▶│  FastAPI Gateway │───▶│ LangGraph Agents │
    │  :8501       │    │  :8000           │    │ :8002            │
    └──────────────┘    └─────────────────┘    └──────────────────┘
                                 │                       │
                    ┌────────────┼───────────────────────┤
                    ▼            ▼                       ▼
           ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐
           │  PostgreSQL  │  │  ChromaDB    │  │ Prometheus +     │
           │  :5432       │  │  :8001       │  │ Grafana :3000    │
           └──────────────┘  └──────────────┘  └──────────────────┘
    ```

    | Service | Port | Purpose |
    |---|---|---|
    | Streamlit UI | 8501 | Chat + upload interface |
    | FastAPI Gateway | 8000 | Auth, routing, metrics |
    | LangGraph Agents | 8002 | Multi-agent RAG/SQL/CV |
    | Vision Service | 8003 | YOLOv8 + Tesseract OCR |
    | Embeddings | 8004 | sentence-transformers |
    | ChromaDB | 8001 | Vector store |
    | PostgreSQL | 5432 | Logs, metadata |
    | MLflow | 5000 | Experiment tracking |
    | Prometheus | 9090 | Metrics collection |
    | Grafana | 3000 | Dashboards |
    """)
