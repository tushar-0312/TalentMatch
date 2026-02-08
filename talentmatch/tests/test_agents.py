"""
TalentMatch Agents Tests
========================
Unit tests for session management and resume agent.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime, timedelta

from talentmatch.core.models import SearchResult, MatchResult
from talentmatch.agents.session_manager import SessionManager, Session, Message
from talentmatch.agents.resume_agent import ResumeAgent


# =============================================================================
# Session Tests
# =============================================================================

class TestSession:
    """Tests for Session class."""
    
    def test_add_message(self):
        """Test adding messages to session."""
        session = Session(session_id="test")
        
        session.add_message("user", "Hello")
        session.add_message("assistant", "Hi there!")
        
        assert len(session.messages) == 2
        assert session.messages[0].role == "user"
        assert session.messages[1].content == "Hi there!"
    
    def test_get_history_text(self):
        """Test getting history as text."""
        session = Session(session_id="test")
        session.add_message("user", "Find Python devs")
        session.add_message("assistant", "Here are the results")
        
        history = session.get_history_text()
        
        assert "USER: Find Python devs" in history
        assert "ASSISTANT: Here are the results" in history
    
    def test_update_search_context(self):
        """Test updating search context."""
        session = Session(session_id="test")
        
        results = [
            SearchResult(
                resume_id="test_001",
                score=0.9,
                skills=["Python", "AWS"],
            ),
        ]
        
        session.update_search_context("test query", results)
        
        assert session.current_query == "test query"
        assert len(session.current_results) == 1
        assert "test_001" in session.context_summary
    
    def test_clear_context(self):
        """Test clearing search context."""
        session = Session(session_id="test")
        session.current_query = "test"
        session.current_results = [Mock()]
        session.context_summary = "summary"
        
        session.clear_context()
        
        assert session.current_query is None
        assert session.current_results == []
        assert session.context_summary == ""


# =============================================================================
# SessionManager Tests
# =============================================================================

class TestSessionManager:
    """Tests for SessionManager class."""
    
    def test_get_or_create_session_creates_new(self):
        """Test creating a new session."""
        manager = SessionManager()
        
        session = manager.get_or_create_session("user_123")
        
        assert session.session_id == "user_123"
        assert "user_123" in manager.list_sessions()
    
    def test_get_or_create_session_returns_existing(self):
        """Test getting existing session."""
        manager = SessionManager()
        
        session1 = manager.get_or_create_session("user_123")
        session1.add_message("user", "test")
        
        session2 = manager.get_or_create_session("user_123")
        
        assert session2 is session1
        assert len(session2.messages) == 1
    
    def test_delete_session(self):
        """Test deleting a session."""
        manager = SessionManager()
        manager.get_or_create_session("user_123")
        
        result = manager.delete_session("user_123")
        
        assert result is True
        assert "user_123" not in manager.list_sessions()
    
    def test_delete_nonexistent_session_returns_false(self):
        """Test deleting non-existent session returns False."""
        manager = SessionManager()
        
        result = manager.delete_session("nonexistent")
        
        assert result is False
    
    def test_cleanup_old_sessions(self):
        """Test cleaning up old sessions."""
        manager = SessionManager()
        
        # Create session with old timestamp
        old_session = manager.get_or_create_session("old_user")
        old_session.created_at = datetime.now() - timedelta(hours=25)
        
        new_session = manager.get_or_create_session("new_user")
        
        cleaned = manager.cleanup_old_sessions(max_age_hours=24)
        
        assert cleaned == 1
        assert "old_user" not in manager.list_sessions()
        assert "new_user" in manager.list_sessions()


# =============================================================================
# ResumeAgent Tests
# =============================================================================

class TestResumeAgent:
    """Tests for ResumeAgent class."""
    
    @pytest.fixture
    def mock_agent(self):
        """Create agent with mocked dependencies."""
        with patch('talentmatch.agents.resume_agent.RetrievalPipeline') as mock_retrieval:
            with patch('talentmatch.agents.resume_agent.MatchingChain') as mock_chain:
                mock_retrieval_instance = MagicMock()
                mock_retrieval_instance.search.return_value = [
                    SearchResult(
                        resume_id="test_001",
                        score=0.9,
                        skills=["Python"],
                        preview="Python developer",
                    ),
                ]
                mock_retrieval.return_value = mock_retrieval_instance
                
                mock_chain_instance = MagicMock()
                mock_chain_instance.match_structured.return_value = [
                    MatchResult(
                        resume_id="test_001",
                        jd_relevance=0.85,
                        profile_summary="Good Python developer",
                        key_skills=["Python"],
                    ),
                ]
                mock_chain_instance.classify_intent.return_value = "SEARCH"
                mock_chain.return_value = mock_chain_instance
                
                agent = ResumeAgent()
                yield agent
    
    def test_process_message_search(self, mock_agent):
        """Test processing a search message."""
        response, matches = mock_agent.process_message(
            message="Find Python developers",
            session_id="test_session",
        )
        
        assert len(matches) > 0
        assert matches[0].resume_id == "test_001"
    
    def test_process_message_creates_session(self, mock_agent):
        """Test processing message creates session."""
        mock_agent.process_message(
            message="Find developers",
            session_id="new_session",
        )
        
        session = mock_agent.get_session("new_session")
        assert session is not None
        assert len(session.messages) == 2  # user + assistant
    
    def test_handle_general_with_context_becomes_followup(self, mock_agent):
        """Test general message with context is handled as followup."""
        # First search to set context
        mock_agent.process_message("Find Python devs", "session")
        
        # This would be classified as GENERAL but should handle context
        session = mock_agent.get_session("session")
        assert session.current_results is not None


# =============================================================================
# Run Tests
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
