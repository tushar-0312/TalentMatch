"""
TalentMatch Retrieval Pipeline
==============================
Complete retrieval pipeline: expand → search → rerank.
"""

import logging
from typing import List, Optional, Dict, Any

from talentmatch.config import settings
from talentmatch.core.models import SearchQuery, SearchResult
from talentmatch.core.exceptions import RetrievalError
from talentmatch.vectorstore import EmbeddingManager, PineconeStore
from talentmatch.vectorstore.chroma_store import ChromaStore
from talentmatch.retrieval.query_expander import QueryExpander
from talentmatch.retrieval.hybrid_search import HybridSearcher
from talentmatch.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)


class RetrievalPipeline:
    """
    Complete retrieval pipeline with query expansion and reranking.
    
    Pipeline steps:
        1. Query expansion (optional)
        2. Hybrid search (dense + sparse)
        3. Cross-encoder reranking (optional)
    
    Usage:
        pipeline = RetrievalPipeline()
        results = pipeline.search("senior financial analyst with Python")
    """
    
    def __init__(
        self,
        vector_store=None,
        embedding_manager=None,
        query_expander=None,
        reranker=None,
        use_query_expansion: bool = True,
        use_reranking: bool = True,
    ):
        """
        Initialize the retrieval pipeline.
        
        Args:
            vector_store: Vector store instance (creates based on settings if None)
            embedding_manager: Embedding manager (creates default if None)
            query_expander: Query expander (creates default if None)
            reranker: Reranker (creates default if None)
            use_query_expansion: Whether to expand queries
            use_reranking: Whether to rerank results
        """
        self.use_query_expansion = use_query_expansion
        self.use_reranking = use_reranking
        
        # Initialize components
        self.embedding_manager = embedding_manager or EmbeddingManager()
        
        # Vector store - select based on config
        if vector_store:
            self.vector_store = vector_store
        elif settings.vector_store_type == "chroma":
            self.vector_store = ChromaStore(
                dimension=self.embedding_manager.dimension
            )
            logger.info("Using ChromaDB vector store")
        else:
            self.vector_store = PineconeStore(
                dimension=self.embedding_manager.dimension
            )
            logger.info("Using Pinecone vector store")
        
        # Hybrid searcher
        self.searcher = HybridSearcher(
            vector_store=self.vector_store,
            embedding_manager=self.embedding_manager,
        )
        
        # Query expander
        if use_query_expansion:
            self.expander = query_expander or QueryExpander()
        else:
            self.expander = None
        
        # Reranker
        if use_reranking:
            self.reranker = reranker or CrossEncoderReranker()
        else:
            self.reranker = None
    
    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        rerank_top_k: Optional[int] = None,
        alpha: Optional[float] = None,
        filter_dict: Optional[Dict[str, Any]] = None,
        expand_query: Optional[bool] = None,
        rerank: Optional[bool] = None,
    ) -> List[SearchResult]:
        """
        Run the full retrieval pipeline.
        
        Args:
            query: Query string or job description
            top_k: Number of results from initial retrieval
            rerank_top_k: Number of results after reranking
            alpha: Hybrid search alpha
            filter_dict: Metadata filters
            expand_query: Override use_query_expansion
            rerank: Override use_reranking
            
        Returns:
            List[SearchResult]: Final ranked results
        """
        if not query or not query.strip():
            raise RetrievalError("Empty query provided")
        
        top_k = top_k or settings.top_k
        rerank_top_k = rerank_top_k or settings.rerank_top_k
        expand_query = expand_query if expand_query is not None else self.use_query_expansion
        rerank = rerank if rerank is not None else self.use_reranking
        
        logger.info(f"Starting retrieval pipeline for query: {query[:100]}...")
        
        # Step 1: Query expansion
        if expand_query and self.expander:
            search_query = self.expander.expand(query)
            logger.info(
                f"Expanded to {len(search_query.expanded_queries)} variations"
            )
        else:
            search_query = SearchQuery(original_query=query)
        
        # Step 2: Hybrid search
        results = self.searcher.search(
            query=search_query,
            top_k=top_k,
            alpha=alpha,
            filter_dict=filter_dict,
        )
        
        if not results:
            logger.info("No results found")
            return []
        
        # Step 3: Reranking
        if rerank and self.reranker:
            results = self.reranker.rerank(
                results=results,
                query=search_query.get_combined_query(),
                top_k=rerank_top_k,
            )
        
        logger.info(f"Pipeline complete: {len(results)} final results")
        return results
    
    def get_stats(self) -> Dict[str, Any]:
        """Get pipeline statistics."""
        return {
            "vector_store": self.vector_store.get_stats(),
            "use_query_expansion": self.use_query_expansion,
            "use_reranking": self.use_reranking,
            "tfidf_fitted": self.embedding_manager.tfidf_fitted,
        }
