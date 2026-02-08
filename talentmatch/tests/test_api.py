"""
TalentMatch API Tests
=====================
Tests for FastAPI endpoints.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from fastapi.testclient import TestClient


# =============================================================================
# API Tests (require mock agent)
# =============================================================================

class TestAPI:
    """Tests for FastAPI endpoints."""
    
    @pytest.fixture
    def client(self):
        """Create test client with mocked agent."""
        # Import inside fixture to allow patching
        with patch('talentmatch.api.app.ResumeAgent') as mock_agent_class:
            mock_agent = MagicMock()
            mock_agent.process_message.return_value = (
                "Found 2 candidates",
                [
                    MagicMock(
                        resume_id="test_001",
                        filename="resume.pdf",
                        jd_relevance=0.85,
                        profile_summary="Good match",
                        key_skills=["Python"],
                        risks_or_flags=[],
                    ),
                ],
            )
            mock_agent.sessions.get_or_create_session.return_value = MagicMock(
                session_id="test_session"
            )
            mock_agent.retrieval.vector_store.get_stats.return_value = {
                "total_count": 100
            }
            mock_agent.retrieval.search.return_value = []
            mock_agent.sessions.list_sessions.return_value = ["session1"]
            mock_agent.clear_session.return_value = True
            mock_agent_class.return_value = mock_agent
            
            # Reload app module to pick up mock
            from talentmatch.api import app
            from talentmatch.api.app import _agent
            
            # Set the global agent
            import talentmatch.api.app as app_module
            app_module._agent = mock_agent
            
            from talentmatch.api.app import app as fastapi_app
            yield TestClient(fastapi_app)
    
    def test_health_endpoint(self, client):
        """Test health check endpoint."""
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
    
    def test_chat_endpoint(self, client):
        """Test chat endpoint."""
        response = client.post("/chat", json={
            "message": "Find Python developers",
            "session_id": "test_session",
        })
        
        assert response.status_code == 200
        data = response.json()
        assert "response" in data
        assert "session_id" in data
        assert "matches" in data
    
    def test_search_endpoint(self, client):
        """Test search endpoint."""
        response = client.post("/search", json={
            "query": "Python developer",
            "top_k": 5,
        })
        
        assert response.status_code == 200
        data = response.json()
        assert "query" in data
        assert "results" in data
        assert "count" in data
    
    def test_stats_endpoint(self, client):
        """Test stats endpoint."""
        response = client.get("/stats")
        
        assert response.status_code == 200
        data = response.json()
        assert "vector_store" in data or "error" in str(response.text)
    
    def test_delete_session_endpoint(self, client):
        """Test delete session endpoint."""
        response = client.delete("/session/test_session")
        
        # Either success or 404
        assert response.status_code in [200, 404]


# =============================================================================
# Request Model Tests
# =============================================================================

class TestRequestModels:
    """Tests for API request models."""
    
    def test_chat_request_valid(self):
        """Test valid ChatRequest."""
        from talentmatch.api.app import ChatRequest
        
        request = ChatRequest(message="Find developers")
        assert request.message == "Find developers"
        assert request.session_id is None
    
    def test_search_request_valid(self):
        """Test valid SearchRequest."""
        from talentmatch.api.app import SearchRequest
        
        request = SearchRequest(query="Python developer", top_k=10)
        assert request.query == "Python developer"
        assert request.top_k == 10
    
    def test_search_request_defaults(self):
        """Test SearchRequest defaults."""
        from talentmatch.api.app import SearchRequest
        
        request = SearchRequest(query="test")
        assert request.top_k == 5  # Default


# =============================================================================
# Run Tests
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
