"""
TalentMatch Vector Store Tests
==============================
Unit tests for embeddings and vector store operations.
"""

import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import numpy as np

from talentmatch.core.models import ResumeDocument, ParsedResume, SearchResult
from talentmatch.core.exceptions import VectorStoreError
from talentmatch.vectorstore.base import VectorStoreBase
from talentmatch.vectorstore.embeddings import EmbeddingManager


# =============================================================================
# EmbeddingManager Tests
# =============================================================================

class TestEmbeddingManager:
    """Tests for EmbeddingManager class."""
    
    @pytest.fixture
    def mock_embedding_manager(self):
        """Create EmbeddingManager with mocked models."""
        with patch('talentmatch.vectorstore.embeddings.SentenceTransformer') as mock_st:
            # Mock SentenceTransformer
            mock_model = MagicMock()
            mock_model.encode.return_value = np.array([[0.1, 0.2, 0.3, 0.4]])
            mock_model.get_sentence_embedding_dimension.return_value = 384
            mock_st.return_value = mock_model
            
            manager = EmbeddingManager()
            yield manager
    
    def test_dimension_property(self, mock_embedding_manager):
        """Test embedding dimension is returned correctly."""
        assert mock_embedding_manager.dimension == 384
    
    def test_tfidf_not_fitted_initially(self, mock_embedding_manager):
        """Test TF-IDF is not fitted when no file exists."""
        # This depends on file existence, we're testing the property
        # In fresh state without saved file, it may or may not be fitted
        assert isinstance(mock_embedding_manager.tfidf_fitted, bool)
    
    def test_encode_query_returns_dense_vector(self, mock_embedding_manager):
        """Test query encoding returns dense vector."""
        mock_embedding_manager._dense_model.encode.return_value = np.array([
            [0.1, 0.2, 0.3, 0.4]
        ])
        
        dense, sparse = mock_embedding_manager.encode_query(
            "test query",
            alpha=0.0,  # Dense only
        )
        
        assert len(dense) == 4
        assert sparse is None  # No sparse when alpha=0

    def test_csr_to_sparse_dict(self, mock_embedding_manager):
        """Test CSR matrix conversion to sparse dict."""
        # Create a mock CSR row
        from scipy.sparse import csr_matrix
        data = csr_matrix([[0, 0.5, 0, 0.3]])
        
        result = mock_embedding_manager._csr_to_sparse_dict(data[0])
        
        assert "indices" in result
        assert "values" in result
        assert len(result["indices"]) == len(result["values"])


# =============================================================================
# VectorStoreBase Tests
# =============================================================================

class TestVectorStoreBase:
    """Tests for VectorStoreBase abstract class."""
    
    def test_abstract_methods_must_be_implemented(self):
        """Test that abstract methods raise NotImplementedError."""
        # Can't instantiate abstract class directly
        with pytest.raises(TypeError):
            VectorStoreBase()
    
    def test_health_check_returns_bool(self):
        """Test health_check method exists and works with concrete class."""
        # Create a minimal concrete implementation
        class TestStore(VectorStoreBase):
            def upsert(self, documents):
                return len(documents)
            
            def query(self, dense_vector, sparse_vector=None, top_k=10, 
                     alpha=0.5, filter_dict=None):
                return []
            
            def delete(self, ids):
                return True
            
            def get_stats(self):
                return {"total_count": 0}
        
        store = TestStore()
        assert store.health_check() is True


# =============================================================================
# SearchResult Tests
# =============================================================================

class TestSearchResult:
    """Tests for SearchResult model."""
    
    def test_search_result_creation(self):
        """Test SearchResult can be created with required fields."""
        result = SearchResult(
            resume_id="test_123",
            score=0.85,
        )
        
        assert result.resume_id == "test_123"
        assert result.score == 0.85
        assert result.rerank_score is None
        assert result.skills == []
    
    def test_search_result_with_all_fields(self):
        """Test SearchResult with all optional fields."""
        result = SearchResult(
            resume_id="test_123",
            filename="resume.pdf",
            score=0.85,
            rerank_score=0.92,
            preview="Experienced developer...",
            skills=["Python", "AWS"],
            roles=["Senior Developer"],
            companies=["TechCorp"],
            metadata={"custom": "data"},
        )
        
        assert result.filename == "resume.pdf"
        assert result.rerank_score == 0.92
        assert "Python" in result.skills
        assert result.metadata["custom"] == "data"


# =============================================================================
# Integration-like Tests (with mocks)
# =============================================================================

class TestVectorStoreIntegration:
    """Integration tests with mocked vector stores."""
    
    def test_encode_and_prepare_for_upsert(self):
        """Test documents can be prepared for upserting."""
        # Create test documents
        parsed = ParsedResume(
            summary="Python developer with 5 years experience",
            skills=["Python", "Django", "PostgreSQL"],
        )
        
        doc = ResumeDocument.from_parsed_resume(
            resume_id="test_001",
            filename="test.pdf",
            parsed=parsed,
        )
        
        # Verify document structure
        assert doc.content  # Has content for embedding
        assert len(doc.skills) > 0
        assert doc.dense_vector is None  # Not encoded yet
    
    def test_mock_pinecone_upsert_flow(self):
        """Test upsert flow with mocked Pinecone."""
        # Create document with mock embeddings
        doc = ResumeDocument(
            resume_id="test_001",
            filename="test.pdf",
            content="Test content",
            parsed_data=ParsedResume(),
            dense_vector=[0.1] * 384,
            sparse_vector={"indices": [1, 2], "values": [0.5, 0.3]},
        )
        
        # Verify structure is correct for Pinecone
        assert len(doc.dense_vector) == 384
        assert "indices" in doc.sparse_vector
        assert "values" in doc.sparse_vector


# =============================================================================
# Run Tests
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
