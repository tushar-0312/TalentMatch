"""
TalentMatch Reranker
====================
Cross-encoder reranking for improved precision.
"""

import logging
from typing import List, Optional

from sentence_transformers import CrossEncoder

from talentmatch.config import settings
from talentmatch.core.models import SearchResult
from talentmatch.core.exceptions import RetrievalError

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """
    Rerank search results using a cross-encoder model.
    
    Cross-encoders provide more accurate relevance scores than
    bi-encoders but are slower (can't be pre-computed).
    Use for reranking top-k results from initial retrieval.
    
    Usage:
        reranker = CrossEncoderReranker()
        reranked = reranker.rerank(results, query, top_k=5)
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,
    ):
        """
        Initialize the reranker.
        
        Args:
            model_name: Cross-encoder model name (uses config if None)
        """
        self.model_name = model_name or settings.rerank_model
        self._model: Optional[CrossEncoder] = None
        
        self._init_model()
    
    def _init_model(self) -> None:
        """Initialize the cross-encoder model."""
        try:
            self._model = CrossEncoder(self.model_name)
            logger.info(f"Loaded cross-encoder: {self.model_name}")
        except Exception as e:
            raise RetrievalError(
                f"Failed to load reranking model: {self.model_name}",
                details={"error": str(e)}
            )
    
    def rerank(
        self,
        results: List[SearchResult],
        query: str,
        top_k: Optional[int] = None,
    ) -> List[SearchResult]:
        """
        Rerank search results using cross-encoder scores.
        
        Args:
            results: Initial search results
            query: Query text for relevance scoring
            top_k: Number of results to return after reranking
            
        Returns:
            List[SearchResult]: Reranked results
        """
        if not results:
            return []
        
        top_k = top_k or settings.rerank_top_k
        
        # Prepare pairs for scoring
        pairs = [
            (query, result.preview or "")
            for result in results
        ]
        
        # Get cross-encoder scores
        try:
            scores = self._model.predict(pairs)
        except Exception as e:
            raise RetrievalError(
                "Reranking failed",
                details={"error": str(e)}
            )
        
        # Update results with rerank scores
        for result, score in zip(results, scores):
            result.rerank_score = float(score)
        
        # Sort by rerank score (descending)
        reranked = sorted(
            results,
            key=lambda x: x.rerank_score or 0,
            reverse=True,
        )
        
        logger.info(
            f"Reranked {len(results)} results, returning top {top_k}"
        )
        
        return reranked[:top_k]
    
    def score_pair(
        self,
        query: str,
        text: str,
    ) -> float:
        """
        Score a single query-text pair.
        
        Args:
            query: Query text
            text: Document text
            
        Returns:
            float: Relevance score
        """
        score = self._model.predict([(query, text)])[0]
        return float(score)
