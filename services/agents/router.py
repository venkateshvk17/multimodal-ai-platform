"""
Router node — XGBoost-based query classifier (Skill 3, 9)
Routes: rag | sql | vision
"""
from __future__ import annotations
import re


def router_node(state: dict) -> dict:
    """
    Rule-based + keyword router. In production, swap for a trained XGBoost
    classifier (see notebooks/03_query_classifier.ipynb).
    """
    question = state["question"].lower()
    mode = state.get("mode", "auto")

    if mode != "auto":
        route = mode
    else:
        # SQL signals
        sql_patterns = [
            r"\b(how many|count|total|sum|average|list all|show me all|query)\b",
            r"\b(table|row|column|database|sql)\b",
        ]
        # Vision signals
        vision_patterns = [
            r"\b(image|picture|photo|figure|chart|diagram|table in|extract from image)\b",
            r"\b(ocr|detect|recognize|identify in)\b",
        ]

        if any(re.search(p, question) for p in sql_patterns):
            route = "sql"
        elif any(re.search(p, question) for p in vision_patterns):
            route = "vision"
        else:
            route = "rag"

    return {**state, "route": route}
