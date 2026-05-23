# 🧠 MultiModal AI Platform

> **Document Intelligence + Vision + Real-Time Agents** — One unified system

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green?logo=fastapi)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-Compose-blue?logo=docker)](https://docker.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agents-orange)](https://langchain.com)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Vision-red)](https://ultralytics.com)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-VectorStore-purple)](https://chromadb.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 🎯 What This Project Does

A **production-grade multimodal AI platform** that:

1. **Ingests** PDFs and images via drag-and-drop UI
2. **Extracts** tables/figures with YOLOv8 computer vision + OCR
3. **Embeds** content using `sentence-transformers` (free, local)
4. **Retrieves** semantically with ChromaDB vector store (RAG)
5. **Answers** via LangGraph multi-agent system (RAG agent + SQL agent + CV agent)
6. **Monitors** everything with Prometheus + Grafana dashboards

---

## 🏗️ System Architecture

```
┌──────────────┐    ┌─────────────────┐    ┌──────────────────┐
│  Streamlit   │───▶│  FastAPI Gateway │───▶│ LangGraph Agents │
│  UI (chat +  │    │  Auth, routing,  │    │ RAG/SQL/CV router│
│   upload)    │    │    metrics       │    └──────────────────┘
└──────────────┘    └─────────────────┘              │
                                                      ▼
┌──────────────┐    ┌─────────────────┐    ┌──────────────────┐
│  ChromaDB    │◀───│   PostgreSQL    │    │ Prometheus +     │
│  Vector      │    │  Query logs,    │    │ Grafana (live    │
│  Store       │    │    users        │    │  monitoring)     │
└──────────────┘    └─────────────────┘    └──────────────────┘
```

### 6 Services (docker-compose / K8s)
| Service | Role |
|---|---|
| `streamlit-ui` | User chat + document upload |
| `fastapi-gateway` | Auth, routing, Prometheus metrics |
| `langgraph-agents` | RAG / SQL / CV multi-agent router |
| `chromadb` | Vector store for embeddings |
| `postgresql` | Query logs, users, metadata |
| `prometheus + grafana` | Live monitoring & dashboards |

---

## 📚 15 Skills Demonstrated

| # | Skill | Technologies |
|---|---|---|
| 1 | Python Advanced | asyncio, Pydantic v2, dataclasses |
| 2 | Math for ML | NumPy, cosine similarity, dot product |
| 3 | Scikit-learn & Classical ML | XGBoost, clustering, SHAP |
| 4 | Feature Engineering & EDA | Pandas, Seaborn, token stats |
| 5 | PyTorch & Deep Learning | PyTorch, LoRA fine-tune, autograd |
| 6 | Transformers & HuggingFace NLP | HuggingFace, Mistral-7B, BERT NER |
| 7 | Computer Vision | YOLOv8, OpenCV, Tesseract OCR |
| 8 | MLOps & Deployment | FastAPI, Docker, MLflow, GitHub Actions |
| 9 | GenAI & LLM Agents | LangGraph, tool calling, multi-agent |
| 10 | SQL & Data Engineering | PostgreSQL, SQLAlchemy, Alembic |
| 11 | Cloud ML Platforms | AWS S3, EC2, ECR, Lambda |
| 12 | ML System Design | Architecture ADR, latency benchmarks |
| 13 | Model Monitoring & Observability | Prometheus, Grafana, RAGAS eval |
| 14 | Kubernetes Basics | kubectl, Deployment, HPA, ConfigMap |
| 15 | Testing & Code Quality | pytest, coverage, ruff, pre-commit |

---

## 🚀 Quick Start (WSL / Linux)

### Prerequisites
- Docker Desktop (WSL2 backend enabled)
- Python 3.11+
- Git

### 1. Clone & Setup
```bash
git clone https://github.com/venkateshvk17/multimodal-ai-platform.git
cd multimodal-ai-platform
chmod +x scripts/setup.sh
./scripts/setup.sh
```

### 2. Start All Services
```bash
docker-compose up --build
```

### 3. Access
| Service | URL |
|---|---|
| Streamlit UI | http://localhost:8501 |
| FastAPI Docs | http://localhost:8000/docs |
| Grafana | http://localhost:3000 (admin/admin) |
| Prometheus | http://localhost:9090 |
| MLflow | http://localhost:5000 |

---

## 🗓️ 10-Week Build Timeline

| Week | Module | Skills |
|---|---|---|
| W1 | Setup + RAG core + PostgreSQL | 1, 3, 10 |
| W2 | Computer vision pipeline | 7, 4 |
| W3 | NLP enrichment + classifier | 2, 6, 3 |
| W4 | LangGraph multi-agent system | 9 |
| W5 | LoRA fine-tuning pipeline | 5 |
| W6 | Monitoring + observability | 13 |
| W7 | Testing + code quality | 15 |
| W8 | AWS cloud deployment | 11 |
| W9 | Kubernetes manifests | 14 |
| W10 | Portfolio, demo video, README | 12 |

---

## 📁 Project Structure

```
multimodal-ai-platform/
├── services/
│   ├── api/          # FastAPI gateway
│   ├── agents/       # LangGraph multi-agent system
│   ├── vision/       # YOLOv8 + OCR pipeline
│   └── embeddings/   # sentence-transformers RAG
├── ui/               # Streamlit frontend
├── db/               # PostgreSQL + Alembic migrations
├── monitoring/       # Prometheus + Grafana configs
├── k8s/              # Kubernetes manifests
├── tests/            # pytest suite (80%+ coverage)
├── notebooks/        # EDA + experiments
├── scripts/          # Setup + deployment scripts
└── .github/workflows/ # CI/CD pipelines
```

---

## 🧪 Running Tests

```bash
# Install dev dependencies
pip install -r requirements-dev.txt

# Run full test suite
pytest tests/ -v --cov=services --cov-report=html

# Linting
ruff check .
```

---

## 📊 Architecture Decision Records

See [`docs/ADR.md`](docs/ADR.md) for architectural decisions including:
- Why ChromaDB over Pinecone (cost: free vs $70/mo)
- Why sentence-transformers over OpenAI embeddings (free, offline, GDPR-safe)
- Why LangGraph over plain LangChain (stateful agents, better for prod)
- Why FastAPI over Flask (async, OpenAPI auto-docs, Pydantic v2)

---

## 📄 License

MIT © 2024 [venkateshvk17](https://github.com/venkateshvk17)
