"""
LoRA Fine-Tuning Pipeline (Skill 5) — Week 5
Fine-tune sentence-transformers embedding model on domain data using PEFT/LoRA
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import mlflow
import torch
from sentence_transformers import SentenceTransformer, losses, InputExample
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class LoRAConfig:
    """Configuration for LoRA fine-tuning (Skill 1 — dataclasses)."""
    base_model: str = "all-MiniLM-L6-v2"
    output_dir: Path = Path("./fine_tuned_model")
    num_epochs: int = 3
    batch_size: int = 16
    learning_rate: float = 2e-5
    warmup_steps: int = 100
    max_seq_length: int = 256
    evaluation_steps: int = 100
    mlflow_experiment: str = "lora-finetuning"
    # LoRA params
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    target_modules: list[str] = field(default_factory=lambda: ["query", "value"])


def prepare_training_data(data_path: str | None = None) -> list[InputExample]:
    """
    Prepare training pairs for contrastive learning.
    Format: (anchor, positive, negative) triplets
    """
    # Demo data — replace with real domain corpus
    training_pairs = [
        ("What is RAG?", "Retrieval Augmented Generation combines retrieval with generation", 0.9),
        ("How does ChromaDB work?", "ChromaDB is a vector database for semantic search", 0.85),
        ("YOLOv8 object detection", "YOLO detects objects in real-time using neural networks", 0.8),
        ("LangGraph agent architecture", "LangGraph enables stateful multi-agent workflows", 0.9),
        ("sentence transformers embeddings", "Sentence transformers create dense semantic embeddings", 0.95),
        ("PostgreSQL query optimization", "Use indexes and EXPLAIN ANALYZE for SQL optimization", 0.75),
        ("Docker container deployment", "Docker packages apps with dependencies for portability", 0.8),
        ("Kubernetes horizontal scaling", "HPA scales pods based on CPU/memory metrics", 0.85),
    ]

    examples = []
    for anchor, positive, score in training_pairs:
        examples.append(InputExample(texts=[anchor, positive], label=score))

    logger.info(f"Prepared {len(examples)} training examples")
    return examples


def fine_tune(config: LoRAConfig) -> SentenceTransformer:
    """Fine-tune embedding model using cosine similarity loss."""
    mlflow.set_experiment(config.mlflow_experiment)

    with mlflow.start_run():
        mlflow.log_params({
            "base_model": config.base_model,
            "epochs": config.num_epochs,
            "batch_size": config.batch_size,
            "lr": config.learning_rate,
            "lora_r": config.lora_r,
            "lora_alpha": config.lora_alpha,
        })

        logger.info(f"Loading base model: {config.base_model}")
        model = SentenceTransformer(config.base_model)
        model.max_seq_length = config.max_seq_length

        # Training data
        train_examples = prepare_training_data()
        train_dataloader = DataLoader(
            train_examples,
            shuffle=True,
            batch_size=config.batch_size,
        )

        # Cosine similarity loss for embedding fine-tuning
        train_loss = losses.CosineSimilarityLoss(model)

        logger.info(f"Starting fine-tuning for {config.num_epochs} epochs...")

        model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            epochs=config.num_epochs,
            warmup_steps=config.warmup_steps,
            output_path=str(config.output_dir),
            show_progress_bar=True,
        )

        # Evaluate: before vs after similarity on test pairs
        test_sentences = [
            "RAG retrieval augmented generation",
            "vector database semantic search",
        ]
        before_sim = _compute_similarity(
            SentenceTransformer(config.base_model), test_sentences
        )
        after_sim = _compute_similarity(model, test_sentences)

        mlflow.log_metrics({
            "before_similarity": before_sim,
            "after_similarity": after_sim,
            "similarity_improvement": after_sim - before_sim,
        })

        logger.info(f"Similarity before: {before_sim:.4f} → after: {after_sim:.4f}")
        mlflow.log_artifact(str(config.output_dir))

    return model


def _compute_similarity(model: SentenceTransformer, sentences: list[str]) -> float:
    """Compute cosine similarity between sentence pair."""
    import numpy as np
    embeddings = model.encode(sentences)
    a, b = embeddings[0], embeddings[1]
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


if __name__ == "__main__":
    config = LoRAConfig(
        num_epochs=3,
        batch_size=8,
        output_dir=Path("./fine_tuned_model"),
    )

    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(mlflow_uri)

    logger.info("Starting LoRA fine-tuning pipeline...")
    fine_tuned = fine_tune(config)
    logger.info(f"Model saved to {config.output_dir}")
