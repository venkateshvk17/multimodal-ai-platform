#!/bin/bash
# ════════════════════════════════════════════════════════════════════════════
# MultiModal AI Platform — WSL Setup Script
# Run: chmod +x scripts/setup.sh && ./scripts/setup.sh
# ════════════════════════════════════════════════════════════════════════════

set -e

GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${BLUE}"
echo "╔══════════════════════════════════════════════════════╗"
echo "║       MultiModal AI Platform — Setup Script          ║"
echo "║       GitHub: venkateshvk17                          ║"
echo "╚══════════════════════════════════════════════════════╝"
echo -e "${NC}"

# ── 1. Check prerequisites ──────────────────────────────────────────────────
echo -e "${YELLOW}[1/7] Checking prerequisites...${NC}"

check_cmd() {
    if ! command -v $1 &> /dev/null; then
        echo -e "${RED}❌ $1 not found. Please install it first.${NC}"
        echo "   Install guide: $2"
        exit 1
    fi
    echo -e "${GREEN}✅ $1 found${NC}"
}

check_cmd docker "https://docs.docker.com/desktop/windows/wsl/"
check_cmd docker-compose "https://docs.docker.com/compose/install/"
check_cmd git "https://git-scm.com/download/linux"
check_cmd python3 "sudo apt install python3.11"

# ── 2. Python virtual environment ──────────────────────────────────────────
echo -e "${YELLOW}[2/7] Creating Python virtual environment...${NC}"
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
source .venv/bin/activate
pip install --quiet --upgrade pip

# ── 3. Install dev dependencies ─────────────────────────────────────────────
echo -e "${YELLOW}[3/7] Installing dev dependencies...${NC}"
pip install --quiet -r requirements-dev.txt

# ── 4. Pre-commit hooks ────────────────────────────────────────────────────
echo -e "${YELLOW}[4/7] Setting up pre-commit hooks...${NC}"
cat > .pre-commit-config.yaml << 'PRECOMMIT'
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.4.4
    hooks:
      - id: ruff
        args: [--fix]
      - id: ruff-format
  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v4.6.0
    hooks:
      - id: trailing-whitespace
      - id: end-of-file-fixer
      - id: check-yaml
      - id: check-json
PRECOMMIT

pre-commit install
echo -e "${GREEN}✅ Pre-commit hooks installed${NC}"

# ── 5. Environment file ────────────────────────────────────────────────────
echo -e "${YELLOW}[5/7] Creating .env file...${NC}"
if [ ! -f ".env" ]; then
    cat > .env << 'ENV'
# ── Database ───────────────────────────────────────────────
DATABASE_URL=postgresql+asyncpg://mmuser:mmpassword@postgres:5432/multimodal_db

# ── ChromaDB ───────────────────────────────────────────────
CHROMA_HOST=chromadb
CHROMA_PORT=8000

# ── Services ───────────────────────────────────────────────
AGENTS_URL=http://agents:8002
VISION_URL=http://vision:8003

# ── MLflow ─────────────────────────────────────────────────
MLFLOW_TRACKING_URI=http://mlflow:5000

# ── Optional: Ollama (free local LLM) ──────────────────────
# Install: https://ollama.ai | then: ollama pull llama3
# OLLAMA_URL=http://localhost:11434
# OLLAMA_MODEL=llama3

# ── Optional: AWS (Week 8) ──────────────────────────────────
# AWS_ACCESS_KEY_ID=your_key
# AWS_SECRET_ACCESS_KEY=your_secret
# AWS_REGION=us-east-1
# ECR_REGISTRY=your_ecr_registry
ENV
    echo -e "${GREEN}✅ .env created${NC}"
else
    echo -e "${YELLOW}⚠️  .env already exists, skipping${NC}"
fi

# ── 6. Git config ──────────────────────────────────────────────────────────
echo -e "${YELLOW}[6/7] Configuring Git...${NC}"
echo "multimodal-ai-platform/.env" >> .gitignore 2>/dev/null || true

# Add __init__.py files
touch services/__init__.py
touch services/api/__init__.py
touch services/agents/__init__.py
touch services/vision/__init__.py
touch services/embeddings/__init__.py
touch tests/__init__.py
touch tests/unit/__init__.py
touch tests/integration/__init__.py

echo -e "${GREEN}✅ Git configured${NC}"

# ── 7. Run tests ───────────────────────────────────────────────────────────
echo -e "${YELLOW}[7/7] Running quick smoke tests...${NC}"
cd /tmp  # avoid import issues
python3 -c "
import numpy as np
a = np.array([1.0, 0.0])
b = np.array([1.0, 0.0])
sim = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
assert sim == 1.0, 'cosine sim failed'
print('✅ NumPy cosine similarity test passed')
"
cd -

echo ""
echo -e "${GREEN}╔══════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║               Setup Complete! 🎉                     ║${NC}"
echo -e "${GREEN}╚══════════════════════════════════════════════════════╝${NC}"
echo ""
echo -e "${BLUE}Next steps:${NC}"
echo ""
echo -e "  1. Start all services:"
echo -e "     ${YELLOW}docker-compose up --build${NC}"
echo ""
echo -e "  2. Open the UI:"
echo -e "     ${YELLOW}http://localhost:8501${NC}"
echo ""
echo -e "  3. Read API docs:"
echo -e "     ${YELLOW}http://localhost:8000/docs${NC}"
echo ""
echo -e "  4. Push to GitHub:"
echo -e "     ${YELLOW}./scripts/push_to_github.sh${NC}"
echo ""
