"""
TalentMatch Hybrid Search
=========================
Combines dense and sparse retrieval for best results.
"""

import logging
from typing import List, Optional, Dict, Any

from talentmatch.config import settings
from talentmatch.core.models import SearchQuery, SearchResult
from talentmatch.core.exceptions import RetrievalError
from talentmatch.vectorstore.base import VectorStoreBase
from talentmatch.vectorstore.embeddings import EmbeddingManager

logger = logging.getLogger(__name__)


class HybridSearcher:
    """
    Hybrid search combining dense and sparse retrieval.
    
    Dense search captures semantic meaning.
    Sparse search (TF-IDF) captures exact keyword matches.
    Alpha parameter controls the balance.
    
    Usage:
        searcher = HybridSearcher(vector_store, embedding_manager)
        results = searcher.search("senior financial analyst", top_k=10)
    """
    
    def __init__(
        self,
        vector_store: VectorStoreBase,
        embedding_manager: EmbeddingManager,
        alpha: Optional[float] = None,
    ):
        """
        Initialize hybrid searcher.
        
        Args:
            vector_store: Vector store instance
            embedding_manager: Embedding manager instance
            alpha: Hybrid search alpha (0=dense, 1=sparse)
        """
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager
        self.alpha = alpha if alpha is not None else settings.retrieval_alpha
    
    def search(
        self,
        query: SearchQuery,
        top_k: Optional[int] = None,
        alpha: Optional[float] = None,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """
        Perform hybrid search.
        
        Args:
            query: SearchQuery with original and expanded queries
            top_k: Number of results to return
            alpha: Override default alpha
            filter_dict: Metadata filters
            
        Returns:
            List[SearchResult]: Ranked search results
        """
        top_k = top_k or settings.top_k
        alpha = alpha if alpha is not None else self.alpha
        
        # Combine original and expanded queries
        combined_query = query.get_combined_query()
        
        if not combined_query.strip():
            raise RetrievalError("Empty query provided")
        
        logger.info(
            f"Searching with alpha={alpha}, top_k={top_k}, "
            f"query length={len(combined_query)}"
        )
        
        # Generate embeddings
        try:
            dense_vector, sparse_vector = self.embedding_manager.encode_query(
                combined_query,
                alpha=alpha,
            )
        except Exception as e:
            raise RetrievalError(
                "Failed to encode query",
                details={"error": str(e)}
            )
        
        # Query vector store
        try:
            results = self.vector_store.query(
                dense_vector=dense_vector,
                sparse_vector=sparse_vector,
                top_k=top_k,
                alpha=alpha,
                filter_dict=filter_dict,
            )
        except Exception as e:
            raise RetrievalError(
                "Vector store query failed",
                details={"error": str(e)}
            )
        
        logger.info(f"Retrieved {len(results)} results")
        return results
    
    def search_text(
        self,
        query_text: str,
        top_k: Optional[int] = None,
        alpha: Optional[float] = None,
    ) -> List[SearchResult]:
        """
        Convenience method to search with plain text.
        
        Args:
            query_text: Query string
            top_k: Number of results
            alpha: Hybrid alpha
            
        Returns:
            List[SearchResult]: Search results
        """
        query = SearchQuery(original_query=query_text)
        return self.search(query, top_k=top_k, alpha=alpha)
