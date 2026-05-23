"""CV Agent — delegates to Vision service (YOLOv8 + OCR) (Skill 7, 9)."""
from __future__ import annotations
import logging
import os

import httpx

logger = logging.getLogger(__name__)

VISION_URL = os.getenv("VISION_URL", "http://vision:8003")


def cv_agent_node(state: dict) -> dict:
    """Route vision-related questions to the YOLOv8 + OCR service."""
    question = state["question"]

    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                f"{VISION_URL}/analyze",
                json={"question": question},
            )
            resp.raise_for_status()
            data = resp.json()
            answer = data.get("result", "No vision result returned.")
    except Exception as e:
        logger.warning(f"Vision service unavailable: {e}")
        answer = (
            "The computer vision service is currently unavailable. "
            "Please ensure the vision container is running. "
            f"Error: {e}"
        )

    return {
        **state,
        "cv_result": answer,
        "final_answer": answer,
        "sources": [{"type": "vision", "service": "yolov8+ocr"}],
        "agent_used": "vision",
    }
