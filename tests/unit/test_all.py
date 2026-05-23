"""
Test suite — Skill 15 (pytest, coverage, ruff)
Tests: API endpoints, router logic, RAG agent, SQL agent, math utils
"""
import pytest
import numpy as np
from unittest.mock import MagicMock, patch, AsyncMock


# ── Skill 2: Math for ML tests ────────────────────────────────────────────────
class TestMathForML:
    def test_cosine_similarity_identical(self):
        """Identical vectors should have similarity = 1.0"""
        from services.agents.rag_agent import cosine_similarity
        a = np.array([1.0, 0.0, 0.0])
        assert cosine_similarity(a, a) == pytest.approx(1.0, abs=1e-6)

    def test_cosine_similarity_orthogonal(self):
        """Orthogonal vectors should have similarity ≈ 0"""
        from services.agents.rag_agent import cosine_similarity
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        assert cosine_similarity(a, b) == pytest.approx(0.0, abs=1e-6)

    def test_cosine_similarity_opposite(self):
        """Opposite vectors should have similarity ≈ -1.0"""
        from services.agents.rag_agent import cosine_similarity
        a = np.array([1.0, 0.0])
        b = np.array([-1.0, 0.0])
        assert cosine_similarity(a, b) == pytest.approx(-1.0, abs=1e-6)

    def test_dot_product(self):
        a = np.array([1, 2, 3])
        b = np.array([4, 5, 6])
        assert np.dot(a, b) == 32

    def test_embedding_normalization(self):
        v = np.array([3.0, 4.0])
        norm = np.linalg.norm(v)
        normalized = v / norm
        assert np.linalg.norm(normalized) == pytest.approx(1.0, abs=1e-6)


# ── Skill 9: Router tests ─────────────────────────────────────────────────────
class TestRouter:
    def test_sql_routing_count(self):
        from services.agents.router import router_node
        state = {"question": "how many documents are in the database?", "mode": "auto"}
        result = router_node(state)
        assert result["route"] == "sql"

    def test_sql_routing_list(self):
        from services.agents.router import router_node
        state = {"question": "list all documents", "mode": "auto"}
        result = router_node(state)
        assert result["route"] == "sql"

    def test_vision_routing(self):
        from services.agents.router import router_node
        state = {"question": "extract text from this image", "mode": "auto"}
        result = router_node(state)
        assert result["route"] == "vision"

    def test_rag_routing_default(self):
        from services.agents.router import router_node
        state = {"question": "what is machine learning?", "mode": "auto"}
        result = router_node(state)
        assert result["route"] == "rag"

    def test_forced_mode(self):
        from services.agents.router import router_node
        state = {"question": "how many rows?", "mode": "rag"}
        result = router_node(state)
        assert result["route"] == "rag"  # forced mode overrides


# ── Skill 8: FastAPI tests ────────────────────────────────────────────────────
class TestFastAPI:
    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        # We test with mocked dependencies
        with patch("services.api.main.init_db", new_callable=AsyncMock):
            from services.api.main import app
            return TestClient(app)

    def test_health_endpoint_exists(self, client):
        # Just check route is registered
        routes = [r.path for r in client.app.routes]
        assert "/health" in routes

    def test_metrics_endpoint_exists(self, client):
        routes = [r.path for r in client.app.routes]
        assert "/metrics" in routes


# ── Skill 1: Pydantic v2 validation ──────────────────────────────────────────
class TestPydanticSchemas:
    def test_query_request_valid(self):
        from services.api.main import QueryRequest
        req = QueryRequest(question="What is RAG?")
        assert req.question == "What is RAG?"
        assert req.mode == "auto"
        assert len(req.session_id) == 36  # UUID format

    def test_query_request_invalid_empty(self):
        from services.api.main import QueryRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            QueryRequest(question="")

    def test_query_request_invalid_mode(self):
        from services.api.main import QueryRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            QueryRequest(question="test", mode="invalid_mode")

    def test_query_response_schema(self):
        from services.api.main import QueryResponse
        resp = QueryResponse(
            answer="Test answer",
            agent_used="rag",
            latency_ms=42.5,
            session_id="abc123",
        )
        assert resp.sources == []
        assert resp.latency_ms == 42.5


# ── Skill 3: Scikit-learn classification ─────────────────────────────────────
class TestDocumentClassifier:
    def test_xgboost_import(self):
        import xgboost as xgb
        assert xgb.__version__ is not None

    def test_simple_classification(self):
        from sklearn.datasets import make_classification
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score

        X, y = make_classification(n_samples=100, n_features=10, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

        clf = GradientBoostingClassifier(n_estimators=10)
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds)
        assert acc > 0.5  # Should beat random


# ── Skill 10: SQL model tests ─────────────────────────────────────────────────
class TestSQLModels:
    def test_query_log_fields(self):
        from services.api.models import QueryLog
        assert hasattr(QueryLog, "question")
        assert hasattr(QueryLog, "answer")
        assert hasattr(QueryLog, "agent_used")
        assert hasattr(QueryLog, "latency_ms")
        assert hasattr(QueryLog, "session_id")

    def test_document_model_fields(self):
        from services.api.models import Document
        assert hasattr(Document, "filename")
        assert hasattr(Document, "content_type")
        assert hasattr(Document, "status")
