"""
TalentMatch Generation Tests
============================
Unit tests for prompts, chains, and response formatting.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock

from talentmatch.core.models import SearchResult, MatchResult
from talentmatch.generation.prompts import PromptTemplates
from talentmatch.generation.chains import MatchingChain
from talentmatch.generation.response_formatter import ResponseFormatter


# =============================================================================
# PromptTemplates Tests
# =============================================================================

class TestPromptTemplates:
    """Tests for PromptTemplates class."""
    
    @pytest.fixture
    def prompts(self):
        return PromptTemplates()
    
    def test_get_matching_prompt_includes_query(self, prompts):
        """Test matching prompt includes the query."""
        prompt = prompts.get_matching_prompt(
            query="Python developer",
            sources="[0] John Doe with Python",
        )
        
        assert "Python developer" in prompt
        assert "[0] John Doe with Python" in prompt
    
    def test_get_intent_prompt_includes_message(self, prompts):
        """Test intent prompt includes the message."""
        prompt = prompts.get_intent_prompt("Find candidates")
        
        assert "Find candidates" in prompt
        assert "SEARCH" in prompt
        assert "FOLLOWUP" in prompt
    
    def test_format_context_snippets(self, prompts):
        """Test context snippets formatting."""
        results = [
            SearchResult(
                resume_id="test_001",
                filename="resume.pdf",
                score=0.85,
                skills=["Python", "AWS"],
                roles=["Developer"],
                preview="Experienced Python developer",
            ),
        ]
        
        snippets = prompts.format_context_snippets(results)
        
        assert "[0]" in snippets
        assert "test_001" in snippets
        assert "Python" in snippets


# =============================================================================
# MatchingChain Tests
# =============================================================================

class TestMatchingChain:
    """Tests for MatchingChain class."""
    
    def test_is_available_with_no_llms(self):
        """Test is_available returns False without LLMs."""
        with patch.object(MatchingChain, '_init_llms'):
            chain = MatchingChain()
            chain._primary_llm = None
            chain._fallback_llm = None
            
            assert chain.is_available is False
    
    def test_is_available_with_primary(self):
        """Test is_available returns True with primary LLM."""
        with patch.object(MatchingChain, '_init_llms'):
            chain = MatchingChain()
            chain._primary_llm = Mock()
            chain._fallback_llm = None
            
            assert chain.is_available is True
    
    def test_match_empty_results_returns_message(self):
        """Test matching with empty results returns appropriate message."""
        with patch.object(MatchingChain, '_init_llms'):
            chain = MatchingChain()
            
            result = chain.match("test query", [])
            
            assert "No candidates found" in result
    
    def test_match_structured_empty_results_returns_empty_list(self):
        """Test structured matching with empty results returns empty list."""
        with patch.object(MatchingChain, '_init_llms'):
            chain = MatchingChain()
            
            result = chain.match_structured("test query", [])
            
            assert result == []
    
    def test_classify_intent_search(self):
        """Test intent classification for search."""
        with patch.object(MatchingChain, '_init_llms'):
            chain = MatchingChain()
            chain._primary_llm = Mock()
            chain._primary_llm.invoke.return_value = Mock(content="SEARCH")
            
            result = chain.classify_intent("Find Python developers")
            
            assert result == "SEARCH"
    
    def test_classify_intent_followup(self):
        """Test intent classification for follow-up."""
        with patch.object(MatchingChain, '_init_llms'):
            chain = MatchingChain()
            chain._primary_llm = Mock()
            chain._primary_llm.invoke.return_value = Mock(content="FOLLOWUP")
            
            result = chain.classify_intent("Tell me more about candidate 1")
            
            assert result == "FOLLOWUP"
    
    def test_parse_json_response_cleans_markdown(self):
        """Test JSON response parsing removes markdown."""
        with patch.object(MatchingChain, '_init_llms'):
            chain = MatchingChain()
            
            response = '```json\n[{"resume_id": "test"}]\n```'
            result = chain._parse_json_response(response)
            
            assert result == [{"resume_id": "test"}]


# =============================================================================
# ResponseFormatter Tests
# =============================================================================

class TestResponseFormatter:
    """Tests for ResponseFormatter class."""
    
    @pytest.fixture
    def formatter(self):
        return ResponseFormatter()
    
    def test_search_results_to_markdown_empty(self, formatter):
        """Test formatting empty results."""
        result = formatter.search_results_to_markdown([])
        assert "No candidates found" in result
    
    def test_search_results_to_markdown_with_results(self, formatter):
        """Test formatting results includes key info."""
        results = [
            SearchResult(
                resume_id="test_001",
                filename="resume.pdf",
                score=0.85,
                skills=["Python", "AWS"],
                roles=["Developer"],
            ),
        ]
        
        markdown = formatter.search_results_to_markdown(results)
        
        assert "test_001" in markdown
        assert "0.85" in markdown
        assert "Python" in markdown
    
    def test_match_results_to_markdown_relevance_colors(self, formatter):
        """Test relevance colors in match results."""
        high_match = MatchResult(
            resume_id="high",
            jd_relevance=0.9,
            profile_summary="High match",
        )
        medium_match = MatchResult(
            resume_id="medium",
            jd_relevance=0.6,
            profile_summary="Medium match",
        )
        low_match = MatchResult(
            resume_id="low",
            jd_relevance=0.3,
            profile_summary="Low match",
        )
        
        markdown = formatter.match_results_to_markdown([high_match, medium_match, low_match])
        
        assert "🟢" in markdown  # High
        assert "🟡" in markdown  # Medium
        assert "🔴" in markdown  # Low
    
    def test_match_results_to_dict(self, formatter):
        """Test match results to dict conversion."""
        matches = [
            MatchResult(
                resume_id="test_001",
                filename="resume.pdf",
                jd_relevance=0.85,
                profile_summary="Good match",
                key_skills=["Python"],
            ),
        ]
        
        result = formatter.match_results_to_dict(matches)
        
        assert len(result) == 1
        assert result[0]["resume_id"] == "test_001"
        assert result[0]["jd_relevance"] == 0.85
    
    def test_format_shortlist(self, formatter):
        """Test shortlist formatting."""
        matches = [
            MatchResult(resume_id="a", jd_relevance=0.9, profile_summary="A"),
            MatchResult(resume_id="b", jd_relevance=0.8, profile_summary="B"),
        ]
        
        shortlist = formatter.format_shortlist(matches)
        
        assert "90%" in shortlist
        assert "80%" in shortlist


# =============================================================================
# Run Tests
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
