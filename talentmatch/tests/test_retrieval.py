"""
TalentMatch Retrieval Tests
===========================
Unit tests for query expansion, search, and reranking.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock

from talentmatch.core.models import SearchQuery, SearchResult
from talentmatch.core.exceptions import RetrievalError, LLMError
from talentmatch.retrieval.query_expander import QueryExpander
from talentmatch.retrieval.hybrid_search import HybridSearcher
from talentmatch.retrieval.reranker import CrossEncoderReranker


# =============================================================================
# SearchQuery Tests
# =============================================================================

class TestSearchQuery:
    """Tests for SearchQuery model."""
    
    def test_get_combined_query_original_only(self):
        """Test combined query with only original."""
        query = SearchQuery(original_query="senior developer")
        
        combined = query.get_combined_query()
        
        assert combined == "senior developer"
    
    def test_get_combined_query_with_expansions(self):
        """Test combined query includes expansions."""
        query = SearchQuery(
            original_query="senior developer",
            expanded_queries=[
                "experienced software engineer",
                "lead developer Python",
            ],
        )
        
        combined = query.get_combined_query()
        
        assert "senior developer" in combined
        assert "experienced software engineer" in combined
        assert "lead developer Python" in combined


# =============================================================================
# QueryExpander Tests
# =============================================================================

class TestQueryExpander:
    """Tests for QueryExpander class."""
    
    def test_expand_empty_query_returns_empty(self):
        """Test expanding empty query returns SearchQuery with no expansions."""
        with patch.object(QueryExpander, '_init_llms'):
            expander = QueryExpander()
            
            result = expander.expand("")
            
            assert result.original_query == ""
            assert result.expanded_queries == []
    
    def test_parse_expansions_removes_numbering(self):
        """Test expansion parsing removes numbering."""
        with patch.object(QueryExpander, '_init_llms'):
            expander = QueryExpander()
            
            mock_response = Mock()
            mock_response.content = "1. First variation\n2. Second variation\n3. Third variation"
            
            expansions = expander._parse_expansions(mock_response)
            
            assert "First variation" in expansions
            assert "Second variation" in expansions
            assert "1." not in expansions[0]
    
    def test_parse_expansions_removes_bullets(self):
        """Test expansion parsing removes bullet points."""
        with patch.object(QueryExpander, '_init_llms'):
            expander = QueryExpander()
            
            mock_response = Mock()
            mock_response.content = "- First variation\n* Second variation\n• Third variation"
            
            expansions = expander._parse_expansions(mock_response)
            
            assert len(expansions) == 3
            assert not any(exp.startswith("-") for exp in expansions)
    
    def test_is_available_with_no_llms(self):
        """Test is_available returns False without LLMs."""
        with patch.object(QueryExpander, '_init_llms'):
            expander = QueryExpander()
            expander._primary_llm = None
            expander._fallback_llm = None
            
            assert expander.is_available is False


# =============================================================================
# HybridSearcher Tests
# =============================================================================

class TestHybridSearcher:
    """Tests for HybridSearcher class."""
    
    def test_search_text_creates_search_query(self):
        """Test search_text creates proper SearchQuery."""
        mock_store = Mock()
        mock_store.query.return_value = []
        
        mock_embedding = Mock()
        mock_embedding.encode_query.return_value = ([0.1] * 384, None)
        
        searcher = HybridSearcher(
            vector_store=mock_store,
            embedding_manager=mock_embedding,
        )
        
        results = searcher.search_text("test query")
        
        mock_embedding.encode_query.assert_called_once()
        mock_store.query.assert_called_once()
    
    def test_search_empty_query_raises_error(self):
        """Test searching with empty query raises error."""
        mock_store = Mock()
        mock_embedding = Mock()
        
        searcher = HybridSearcher(
            vector_store=mock_store,
            embedding_manager=mock_embedding,
        )
        
        query = SearchQuery(original_query="")
        
        with pytest.raises(RetrievalError) as excinfo:
            searcher.search(query)
        
        assert "Empty query" in str(excinfo.value)


# =============================================================================
# CrossEncoderReranker Tests
# =============================================================================

class TestCrossEncoderReranker:
    """Tests for CrossEncoderReranker class."""
    
    @pytest.fixture
    def mock_reranker(self):
        """Create reranker with mocked model."""
        with patch('talentmatch.retrieval.reranker.CrossEncoder') as mock_ce:
            mock_model = MagicMock()
            mock_model.predict.return_value = [0.8, 0.6, 0.9]
            mock_ce.return_value = mock_model
            
            reranker = CrossEncoderReranker()
            yield reranker
    
    def test_rerank_empty_results_returns_empty(self, mock_reranker):
        """Test reranking empty results returns empty list."""
        results = mock_reranker.rerank([], "test query")
        assert results == []
    
    def test_rerank_sorts_by_score(self, mock_reranker):
        """Test results are sorted by rerank score."""
        results = [
            SearchResult(resume_id="a", score=0.5, preview="Preview A"),
            SearchResult(resume_id="b", score=0.6, preview="Preview B"),
            SearchResult(resume_id="c", score=0.4, preview="Preview C"),
        ]
        
        # Mock returns [0.8, 0.6, 0.9] for a, b, c
        reranked = mock_reranker.rerank(results, "test query")
        
        # Should be sorted: c (0.9), a (0.8), b (0.6)
        assert reranked[0].resume_id == "c"
        assert reranked[1].resume_id == "a"
        assert reranked[2].resume_id == "b"
    
    def test_rerank_respects_top_k(self, mock_reranker):
        """Test reranking respects top_k limit."""
        results = [
            SearchResult(resume_id="a", score=0.5, preview="Preview A"),
            SearchResult(resume_id="b", score=0.6, preview="Preview B"),
            SearchResult(resume_id="c", score=0.4, preview="Preview C"),
        ]
        
        reranked = mock_reranker.rerank(results, "test query", top_k=2)
        
        assert len(reranked) == 2
    
    def test_rerank_adds_rerank_score(self, mock_reranker):
        """Test reranking adds rerank_score to results."""
        results = [
            SearchResult(resume_id="a", score=0.5, preview="Preview A"),
        ]
        
        mock_reranker._model.predict.return_value = [0.85]
        reranked = mock_reranker.rerank(results, "test query")
        
        assert reranked[0].rerank_score == 0.85
    
    def test_score_pair(self, mock_reranker):
        """Test scoring single pair."""
        mock_reranker._model.predict.return_value = [0.75]
        
        score = mock_reranker.score_pair("query", "document text")
        
        assert score == 0.75


# =============================================================================
# Integration Tests
# =============================================================================

class TestRetrievalIntegration:
    """Integration tests for retrieval pipeline."""
    
    def test_full_search_flow_mock(self):
        """Test full search flow with mocked components."""
        # Mock vector store
        mock_store = Mock()
        mock_store.query.return_value = [
            SearchResult(
                resume_id="test_001",
                score=0.85,
                preview="Senior Python developer...",
                skills=["Python", "Django"],
            ),
            SearchResult(
                resume_id="test_002",
                score=0.75,
                preview="Java developer with experience...",
                skills=["Java", "Spring"],
            ),
        ]
        
        # Mock embedding manager
        mock_embedding = Mock()
        mock_embedding.encode_query.return_value = ([0.1] * 384, None)
        
        # Create searcher
        searcher = HybridSearcher(
            vector_store=mock_store,
            embedding_manager=mock_embedding,
        )
        
        # Search
        results = searcher.search_text("Python developer", top_k=5)
        
        assert len(results) == 2
        assert results[0].resume_id == "test_001"


# =============================================================================
# Run Tests
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
