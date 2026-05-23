"""
Embeddings Service — sentence-transformers + ChromaDB (Skill 2, 6)
FREE: no OpenAI API key needed
"""
from __future__ import annotations

import logging
import os

import chromadb
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)
app = FastAPI(title="Embeddings Service", version="1.0.0")

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        logger.info("Loading sentence-transformers...")
        _model = SentenceTransformer("all-MiniLM-L6-v2", cache_folder="/app/model_cache")
    return _model


class EmbedRequest(BaseModel):
    texts: list[str]
    collection: str = "documents"


class SearchRequest(BaseModel):
    query: str
    collection: str = "documents"
    top_k: int = 5


@app.get("/health")
async def health():
    return {"status": "healthy", "model": "all-MiniLM-L6-v2"}


@app.post("/embed")
async def embed(req: EmbedRequest):
    """Embed texts and return vectors."""
    model = get_model()
    embeddings = model.encode(req.texts)

    # Cosine similarity stats (Skill 2 — Math for ML)
    if len(embeddings) > 1:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized = embeddings / (norms + 1e-10)
        sim_matrix = np.dot(normalized, normalized.T)
        avg_sim = float(sim_matrix[np.triu_indices_from(sim_matrix, k=1)].mean())
    else:
        avg_sim = 1.0

    return {
        "embeddings": embeddings.tolist(),
        "dimension": embeddings.shape[1],
        "count": len(req.texts),
        "avg_pairwise_cosine_similarity": round(avg_sim, 4),
    }


@app.post("/search")
async def search(req: SearchRequest):
    """Semantic search in ChromaDB."""
    model = get_model()
    query_vec = model.encode([req.query]).tolist()

    host = os.getenv("CHROMA_HOST", "chromadb")
    port = int(os.getenv("CHROMA_PORT", "8000"))
    client = chromadb.HttpClient(host=host, port=port)

    try:
        collection = client.get_collection(req.collection)
        results = collection.query(
            query_embeddings=query_vec,
            n_results=req.top_k,
            include=["documents", "metadatas", "distances"],
        )
        return {
            "results": [
                {
                    "text": doc,
                    "metadata": meta,
                    "similarity": round(1 - dist, 4),
                }
                for doc, meta, dist in zip(
                    results["documents"][0],
                    results["metadatas"][0],
                    results["distances"][0],
                )
            ]
        }
    except Exception as e:
        return {"results": [], "error": str(e)}


@app.get("/collections")
async def list_collections():
    """List all ChromaDB collections."""
    host = os.getenv("CHROMA_HOST", "chromadb")
    port = int(os.getenv("CHROMA_PORT", "8000"))
    client = chromadb.HttpClient(host=host, port=port)
    cols = client.list_collections()
    return {"collections": [c.name for c in cols]}
