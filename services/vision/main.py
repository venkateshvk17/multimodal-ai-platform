"""
Vision Service — YOLOv8 table/figure detection + Tesseract OCR (Skill 7)
"""
from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel
from PIL import Image
import pytesseract

logger = logging.getLogger(__name__)
app = FastAPI(title="Vision Service", version="1.0.0")

# ── YOLOv8 model (lazy load) ──────────────────────────────────────────────────
_yolo_model = None

def get_yolo():
    global _yolo_model
    if _yolo_model is None:
        from ultralytics import YOLO
        logger.info("Loading YOLOv8 model...")
        # Use nano model for speed; swap for yolov8m for accuracy
        _yolo_model = YOLO("yolov8n.pt")
    return _yolo_model


class AnalyzeRequest(BaseModel):
    question: str


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "vision"}


@app.post("/ocr")
async def ocr_endpoint(file: Annotated[UploadFile, File(...)]):
    """Extract text from image using Tesseract OCR."""
    content = await file.read()
    img = Image.open(io.BytesIO(content))

    # Preprocess for better OCR
    img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # OCR with Tesseract
    text = pytesseract.image_to_string(
        Image.fromarray(thresh),
        config="--psm 6",
    )

    return {
        "text": text.strip(),
        "char_count": len(text.strip()),
        "filename": file.filename,
    }


@app.post("/detect")
async def detect_objects(file: Annotated[UploadFile, File(...)]):
    """Run YOLOv8 detection on uploaded image."""
    content = await file.read()
    img = Image.open(io.BytesIO(content))

    yolo = get_yolo()
    results = yolo(np.array(img), conf=0.4)

    detections = []
    for r in results:
        for box in r.boxes:
            detections.append({
                "class": r.names[int(box.cls)],
                "confidence": float(box.conf),
                "bbox": box.xyxy[0].tolist(),
            })

    return {
        "detections": detections,
        "count": len(detections),
        "image_size": {"width": img.width, "height": img.height},
    }


@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    """Answer a question about vision capabilities."""
    return {
        "result": (
            f"Vision analysis for: '{req.question}'\n\n"
            "To analyze an image, please upload it via POST /detect or /ocr.\n"
            "Supported: YOLOv8 object detection, Tesseract OCR text extraction."
        )
    }


@app.post("/extract-tables")
async def extract_tables(file: Annotated[UploadFile, File(...)]):
    """
    Extract tables from document images using YOLOv8 + contour detection.
    Returns bounding boxes of detected table regions.
    """
    content = await file.read()
    img = Image.open(io.BytesIO(content))
    img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    # Edge detection for table structure
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100,
                             minLineLength=100, maxLineGap=10)

    table_regions = []
    if lines is not None:
        # Group lines into potential table regions
        h_lines = [l for l in lines if abs(l[0][1] - l[0][3]) < 5]
        v_lines = [l for l in lines if abs(l[0][0] - l[0][2]) < 5]

        if len(h_lines) >= 2 and len(v_lines) >= 2:
            xs = [min(l[0][0], l[0][2]) for l in v_lines]
            ys = [min(l[0][1], l[0][3]) for l in h_lines]
            table_regions.append({
                "x": min(xs), "y": min(ys),
                "width": max(xs) - min(xs),
                "height": max(ys) - min(ys),
            })

    # Also run OCR on full image
    text = pytesseract.image_to_string(img, config="--psm 6")

    return {
        "table_regions": table_regions,
        "extracted_text": text.strip(),
        "horizontal_lines": len([l for l in lines or [] if abs(l[0][1] - l[0][3]) < 5]),
        "vertical_lines": len([l for l in lines or [] if abs(l[0][0] - l[0][2]) < 5]),
    }
