"""
TalentMatch Vector Store Base
=============================
Abstract interface for vector store implementations.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any

from talentmatch.core.models import ResumeDocument, SearchResult


class VectorStoreBase(ABC):
    """
    Abstract base class for vector store implementations.
    
    This interface allows swapping between different vector stores
    (Pinecone, ChromaDB, etc.) without changing application code.
    
    Implementations must handle:
        - Upserting documents with dense and sparse vectors
        - Hybrid search (dense + sparse)
        - Document deletion
    """
    
    @abstractmethod
    def upsert(
        self,
        documents: List[ResumeDocument]
    ) -> int:
        """
        Upsert documents into the vector store.
        
        Args:
            documents: List of ResumeDocument with embeddings
            
        Returns:
            int: Number of documents upserted
        """
        pass
    
    @abstractmethod
    def query(
        self,
        dense_vector: List[float],
        sparse_vector: Optional[Dict[str, Any]] = None,
        top_k: int = 10,
        alpha: float = 0.5,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """
        Query the vector store.
        
        Args:
            dense_vector: Dense embedding vector
            sparse_vector: Sparse TF-IDF vector (optional)
            top_k: Number of results to return
            alpha: Weight for hybrid search (0=dense, 1=sparse)
            filter_dict: Metadata filters
            
        Returns:
            List[SearchResult]: Ranked search results
        """
        pass
    
    @abstractmethod
    def delete(
        self,
        ids: List[str]
    ) -> bool:
        """
        Delete documents by ID.
        
        Args:
            ids: List of document IDs to delete
            
        Returns:
            bool: True if deletion successful
        """
        pass
    
    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """
        Get vector store statistics.
        
        Returns:
            Dict with keys like 'total_count', 'index_name', etc.
        """
        pass
    
    def health_check(self) -> bool:
        """
        Check if vector store is healthy and accessible.
        
        Returns:
            bool: True if healthy
        """
        try:
            self.get_stats()
            return True
        except Exception:
            return False
