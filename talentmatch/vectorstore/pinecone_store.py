"""
TalentMatch Pinecone Vector Store
=================================
Pinecone implementation for hybrid search.
"""

import logging
from typing import List, Optional, Dict, Any

from pinecone import Pinecone, ServerlessSpec

from talentmatch.config import settings
from talentmatch.core.models import ResumeDocument, SearchResult
from talentmatch.core.exceptions import VectorStoreError
from talentmatch.vectorstore.base import VectorStoreBase

logger = logging.getLogger(__name__)


class PineconeStore(VectorStoreBase):
    """
    Pinecone vector store implementation with hybrid search support.
    
    Features:
        - Dense + Sparse (hybrid) search
        - Serverless deployment
        - Metadata filtering
    
    Usage:
        store = PineconeStore()
        
        # Upsert documents
        store.upsert(documents)
        
        # Query
        results = store.query(dense_vector, sparse_vector, top_k=10)
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        index_name: Optional[str] = None,
        dimension: int = 384,
        create_if_missing: bool = True,
    ):
        """
        Initialize Pinecone store.
        
        Args:
            api_key: Pinecone API key (uses config if None)
            index_name: Index name (uses config if None)
            dimension: Vector dimension
            create_if_missing: Create index if it doesn't exist
        """
        self.api_key = api_key or settings.pinecone_api_key
        self.index_name = index_name or settings.pinecone_index_name
        self.dimension = dimension
        
        if not self.api_key:
            raise VectorStoreError(
                "Pinecone API key not configured",
                details={"hint": "Set PINECONE_API_KEY in .env"}
            )
        
        # Initialize Pinecone client
        self._pc = Pinecone(api_key=self.api_key)
        self._index = None
        
        # Setup index
        self._setup_index(create_if_missing)
    
    def _setup_index(self, create_if_missing: bool) -> None:
        """Setup or create the Pinecone index."""
        existing_indexes = [idx["name"] for idx in self._pc.list_indexes()]
        
        if self.index_name not in existing_indexes:
            if create_if_missing:
                logger.info(f"Creating Pinecone index: {self.index_name}")
                self._pc.create_index(
                    name=self.index_name,
                    dimension=self.dimension,
                    metric="dotproduct",  # Required for hybrid search
                    spec=ServerlessSpec(
                        cloud=settings.pinecone_cloud,
                        region=settings.pinecone_region,
                    ),
                )
            else:
                raise VectorStoreError(
                    f"Index not found: {self.index_name}",
                    details={"existing": existing_indexes}
                )
        
        self._index = self._pc.Index(self.index_name)
        logger.info(f"Connected to Pinecone index: {self.index_name}")
    
    def upsert(
        self,
        documents: List[ResumeDocument],
        batch_size: int = 100,
    ) -> int:
        """
        Upsert documents into Pinecone.
        
        Args:
            documents: Documents with embeddings
            batch_size: Batch size for upsert
            
        Returns:
            int: Number of documents upserted
        """
        if not documents:
            return 0
        
        vectors = []
        
        for doc in documents:
            if doc.dense_vector is None:
                logger.warning(f"Skipping doc without embeddings: {doc.resume_id}")
                continue
            
            # Build metadata
            metadata = {
                "resume_id": doc.resume_id,
                "filename": doc.filename,
                "skills": doc.skills[:50],  # Limit for Pinecone metadata
                "roles": doc.roles[:20],
                "companies": doc.companies[:20],
                "text": doc.content[:1500],  # Preview text
            }
            
            vector_record = {
                "id": doc.resume_id,
                "values": doc.dense_vector,
                "metadata": metadata,
            }
            
            # Add sparse values if available
            if doc.sparse_vector:
                vector_record["sparse_values"] = doc.sparse_vector
            
            vectors.append(vector_record)
        
        # Batch upsert
        upserted = 0
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i + batch_size]
            self._index.upsert(vectors=batch)
            upserted += len(batch)
            logger.debug(f"Upserted batch: {upserted}/{len(vectors)}")
        
        logger.info(f"Upserted {upserted} documents to Pinecone")
        return upserted
    
    def query(
        self,
        dense_vector: List[float],
        sparse_vector: Optional[Dict[str, Any]] = None,
        top_k: int = 10,
        alpha: float = 0.5,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """
        Query Pinecone with hybrid search.
        
        Args:
            dense_vector: Dense embedding vector
            sparse_vector: Sparse TF-IDF vector
            top_k: Number of results
            alpha: Not used directly here (applied in EmbeddingManager)
            filter_dict: Metadata filters
            
        Returns:
            List[SearchResult]: Ranked results
        """
        query_params = {
            "vector": dense_vector,
            "top_k": top_k,
            "include_metadata": True,
        }
        
        if sparse_vector:
            query_params["sparse_vector"] = sparse_vector
        
        if filter_dict:
            query_params["filter"] = filter_dict
        
        try:
            response = self._index.query(**query_params)
        except Exception as e:
            raise VectorStoreError(
                "Pinecone query failed",
                details={"error": str(e)}
            )
        
        # Convert to SearchResult objects
        results = []
        for match in response.get("matches", []):
            metadata = match.get("metadata", {}) or {}
            
            result = SearchResult(
                resume_id=match["id"],
                filename=metadata.get("filename", ""),
                score=float(match["score"]),
                preview=metadata.get("text", "")[:500],
                skills=metadata.get("skills", []),
                roles=metadata.get("roles", []),
                companies=metadata.get("companies", []),
                metadata=metadata,
            )
            results.append(result)
        
        return results
    
    def delete(
        self,
        ids: List[str]
    ) -> bool:
        """
        Delete documents by ID.
        
        Args:
            ids: Document IDs to delete
            
        Returns:
            bool: True if successful
        """
        try:
            self._index.delete(ids=ids)
            logger.info(f"Deleted {len(ids)} documents from Pinecone")
            return True
        except Exception as e:
            logger.error(f"Failed to delete documents: {e}")
            return False
    
    def delete_all(self) -> bool:
        """
        Delete all documents in the index.
        
        Returns:
            bool: True if successful
        """
        try:
            self._index.delete(delete_all=True)
            logger.info("Deleted all documents from Pinecone")
            return True
        except Exception as e:
            logger.error(f"Failed to delete all: {e}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get index statistics.
        
        Returns:
            Dict with index stats
        """
        stats = self._index.describe_index_stats()
        return {
            "index_name": self.index_name,
            "total_count": stats.get("total_vector_count", 0),
            "dimension": stats.get("dimension", self.dimension),
            "namespaces": stats.get("namespaces", {}),
        }
