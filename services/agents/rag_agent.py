"""
RAG Agent — ChromaDB retrieval + local answer generation (Skill 9, 2)
Uses sentence-transformers for FREE embeddings (no API key needed)
Math: cosine similarity for semantic retrieval (Skill 2)
"""
from __future__ import annotations

import logging
import os
import numpy as np

import chromadb
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# ── Embedding model (FREE, runs locally) ──────────────────────────────────────
_model: SentenceTransformer | None = None

def get_embedding_model() -> SentenceTransformer:
    global _model
    if _model is None:
        logger.info("Loading sentence-transformers model...")
        _model = SentenceTransformer(
            "all-MiniLM-L6-v2",  # 22MB, fast, good quality
            cache_folder="/app/model_cache",
        )
    return _model


def get_chroma_client() -> chromadb.HttpClient:
    host = os.getenv("CHROMA_HOST", "chromadb")
    port = int(os.getenv("CHROMA_PORT", "8000"))
    return chromadb.HttpClient(host=host, port=port)


# ── Math for ML: cosine similarity (Skill 2) ─────────────────────────────────
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Manually compute cosine similarity — demonstrates Skill 2."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def rag_agent_node(state: dict) -> dict:
    """
    RAG pipeline:
    1. Embed query with sentence-transformers
    2. Retrieve top-k chunks from ChromaDB
    3. Build context + generate answer (template-based for free tier)
    """
    question = state["question"]

    try:
        model = get_embedding_model()
        query_embedding = model.encode(question).tolist()

        client = get_chroma_client()
        collection = client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"},
        )

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=5,
            include=["documents", "metadatas", "distances"],
        )

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        if not docs:
            answer = (
                "I couldn't find relevant information in the uploaded documents. "
                "Please upload a PDF or image first."
            )
            sources = []
        else:
            # Build context from retrieved chunks
            context_parts = []
            sources = []
            for doc, meta, dist in zip(docs, metas, distances):
                similarity = 1 - dist  # ChromaDB cosine distance → similarity
                context_parts.append(f"[Source: {meta.get('filename', 'unknown')}]\n{doc}")
                sources.append({
                    "content": doc[:200],
                    "filename": meta.get("filename", "unknown"),
                    "page": meta.get("page", 0),
                    "similarity": round(similarity, 3),
                })

            context = "\n\n---\n\n".join(context_parts[:3])
            answer = _generate_answer(question, context)

    except Exception as e:
        logger.error(f"RAG agent error: {e}")
        answer = f"RAG retrieval failed: {e}"
        sources = []

    return {
        **state,
        "rag_result": answer,
        "final_answer": answer,
        "sources": sources,
        "agent_used": "rag",
    }


def _generate_answer(question: str, context: str) -> str:
    """
    Template-based answer generation (free tier).
    In production with Ollama: use llm.invoke(prompt).
    """
    answer = (
        f"Based on the retrieved documents:\n\n"
        f"{context[:800]}\n\n"
        f"**Answer to '{question}':**\n"
        f"The documents contain relevant information as shown above. "
        f"For a more detailed analysis, consider enabling Ollama (llama3) "
        f"by setting OLLAMA_URL in your .env file."
    )
    return answer
