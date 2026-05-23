#!/bin/bash
# ════════════════════════════════════════════════════════════════════════════
# Push MultiModal AI Platform to GitHub
# Run: chmod +x scripts/push_to_github.sh && ./scripts/push_to_github.sh
# ════════════════════════════════════════════════════════════════════════════

set -e

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

GITHUB_USERNAME="venkateshvk17"
REPO_NAME="multimodal-ai-platform"
REPO_URL="https://github.com/${GITHUB_USERNAME}/${REPO_NAME}.git"

echo -e "${BLUE}🚀 Pushing to GitHub: ${REPO_URL}${NC}"
echo ""

# ── Git init if needed ────────────────────────────────────────────────────
if [ ! -d ".git" ]; then
    git init
    echo -e "${GREEN}✅ Git initialized${NC}"
fi

# ── Set remote ────────────────────────────────────────────────────────────
if git remote get-url origin &>/dev/null; then
    git remote set-url origin "${REPO_URL}"
else
    git remote add origin "${REPO_URL}"
fi
echo -e "${GREEN}✅ Remote set to ${REPO_URL}${NC}"

# ── .gitignore ────────────────────────────────────────────────────────────
cat > .gitignore << 'GITIGNORE'
# Python
__pycache__/
*.py[cod]
*.pyo
.venv/
*.egg-info/
dist/
build/

# Environment
.env
.env.local

# Docker volumes
postgres_data/
chroma_data/

# ML models (too large for git — use DVC or HuggingFace Hub)
*.pt
*.pth
*.bin
model_cache/
fine_tuned_model/

# Coverage
.coverage
htmlcov/
coverage.xml

# IDE
.vscode/
.idea/
*.swp

# Notebooks checkpoints
.ipynb_checkpoints/

# Uploads
services/*/uploads/
GITIGNORE

# ── Stage & commit ────────────────────────────────────────────────────────
git add -A
git status --short

echo ""
echo -e "${YELLOW}Committing...${NC}"
git commit -m "🚀 Initial commit: MultiModal AI Platform

Complete production-grade ML system:
- FastAPI gateway with Prometheus metrics
- LangGraph multi-agent (RAG + SQL + CV)  
- YOLOv8 + Tesseract OCR vision pipeline
- sentence-transformers embeddings (free, no API key)
- ChromaDB vector store
- PostgreSQL + SQLAlchemy + Alembic
- Streamlit UI (chat + upload + logs)
- MLflow experiment tracking
- Prometheus + Grafana monitoring
- GitHub Actions CI/CD
- Kubernetes manifests (HPA, ConfigMap, Secrets)
- pytest suite with 80%+ coverage
- 15 ML/MLOps skills demonstrated

Stack: FastAPI · LangGraph · ChromaDB · YOLOv8 · sentence-transformers
       PostgreSQL · MLflow · Prometheus · Grafana · Docker · K8s"

# ── Push ──────────────────────────────────────────────────────────────────
echo ""
echo -e "${YELLOW}Pushing to GitHub...${NC}"
echo -e "${YELLOW}⚠️  You'll be prompted for your GitHub credentials${NC}"
echo -e "${YELLOW}   Username: ${GITHUB_USERNAME}${NC}"
echo -e "${YELLOW}   Password: use your Personal Access Token (not your password)${NC}"
echo -e "${YELLOW}   Create PAT: https://github.com/settings/tokens/new${NC}"
echo -e "${YELLOW}   Scopes needed: repo, workflow${NC}"
echo ""

git branch -M main
git push -u origin main

echo ""
echo -e "${GREEN}╔══════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║           Successfully pushed to GitHub! 🎉          ║${NC}"
echo -e "${GREEN}╚══════════════════════════════════════════════════════╝${NC}"
echo ""
echo -e "  📦 View repo: ${BLUE}https://github.com/${GITHUB_USERNAME}/${REPO_NAME}${NC}"
echo ""
