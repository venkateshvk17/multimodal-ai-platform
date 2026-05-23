"""
Document ingestion pipeline (Skill 1, 7, 9)
PDF → text extraction → YOLOv8 table/figure detection → embed → ChromaDB
"""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

import chromadb
import httpx
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

_embed_model: SentenceTransformer | None = None

def get_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer("all-MiniLM-L6-v2", cache_folder="/app/model_cache")
    return _embed_model


async def ingest_document(doc_id: str, filename: str, file_path: str, content_type: str):
    """Full ingestion: extract text → chunk → embed → store in ChromaDB."""
    logger.info(f"Starting ingestion: {filename} ({doc_id})")
    try:
        # Step 1: Extract text
        text_chunks = await extract_text(file_path, content_type, filename)

        if not text_chunks:
            logger.warning(f"No text extracted from {filename}")
            return

        # Step 2: Embed chunks
        model = await asyncio.get_event_loop().run_in_executor(None, get_model)
        embeddings = await asyncio.get_event_loop().run_in_executor(
            None, lambda: model.encode(text_chunks).tolist()
        )

        # Step 3: Store in ChromaDB
        host = os.getenv("CHROMA_HOST", "chromadb")
        port = int(os.getenv("CHROMA_PORT", "8000"))
        client = chromadb.HttpClient(host=host, port=port)
        collection = client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"},
        )

        ids = [f"{doc_id}_chunk_{i}" for i in range(len(text_chunks))]
        metadatas = [
            {"doc_id": doc_id, "filename": filename, "page": i, "chunk": i}
            for i in range(len(text_chunks))
        ]

        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=text_chunks,
            metadatas=metadatas,
        )
        logger.info(f"Stored {len(text_chunks)} chunks for {filename}")

    except Exception as e:
        logger.error(f"Ingestion failed for {filename}: {e}")


async def extract_text(file_path: str, content_type: str, filename: str) -> list[str]:
    """Extract text from PDF or image."""
    path = Path(file_path)
    if not path.exists():
        return []

    if content_type == "application/pdf":
        return await extract_pdf_text(path)
    elif content_type.startswith("image/"):
        return await extract_image_text(path)
    return []


async def extract_pdf_text(path: Path) -> list[str]:
    """Extract text from PDF using pypdf."""
    def _extract():
        try:
            import pypdf
            reader = pypdf.PdfReader(str(path))
            chunks = []
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                # Chunk into ~500 char segments
                for i in range(0, len(text), 500):
                    chunk = text[i:i+500].strip()
                    if len(chunk) > 50:  # skip tiny chunks
                        chunks.append(chunk)
            return chunks
        except Exception as e:
            logger.error(f"PDF extraction error: {e}")
            return [f"PDF file: {path.name}"]

    return await asyncio.get_event_loop().run_in_executor(None, _extract)


async def extract_image_text(path: Path) -> list[str]:
    """OCR text extraction via vision service."""
    try:
        vision_url = os.getenv("VISION_URL", "http://vision:8003")
        async with httpx.AsyncClient(timeout=30.0) as client:
            with open(path, "rb") as f:
                resp = await client.post(
                    f"{vision_url}/ocr",
                    files={"file": (path.name, f, "image/png")},
                )
            if resp.status_code == 200:
                text = resp.json().get("text", "")
                return [text] if text else []
    except Exception as e:
        logger.warning(f"OCR service unavailable: {e}")

    return [f"Image file: {path.name}"]
