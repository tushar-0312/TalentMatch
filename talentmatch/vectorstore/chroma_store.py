"""
TalentMatch ChromaDB Vector Store (Local Alternative)
======================================================
ChromaDB implementation for local development and testing.
"""

import logging
from pathlib import Path
from typing import List, Optional, Dict, Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from talentmatch.config import settings
from talentmatch.core.models import ResumeDocument, SearchResult
from talentmatch.core.exceptions import VectorStoreError
from talentmatch.vectorstore.base import VectorStoreBase

logger = logging.getLogger(__name__)


class ChromaStore(VectorStoreBase):
    """
    ChromaDB vector store implementation for local development.
    
    Features:
        - Persistent local storage
        - No API key required
        - Great for testing and development
    
    Note: ChromaDB doesn't natively support hybrid search like Pinecone.
    This implementation uses dense search only, with metadata-based filtering.
    
    Usage:
        store = ChromaStore()
        store.upsert(documents)
        results = store.query(dense_vector, top_k=10)
    """
    
    def __init__(
        self,
        dimension: int = 384,
        persist_directory: Optional[str] = None,
        collection_name: str = "resumes",
    ):
        """
        Initialize ChromaDB store.
        
        Args:
            dimension: Embedding dimension (ignored but kept for API compatibility)
            persist_directory: Directory for persistent storage
            collection_name: Name of the collection
        """
        self.dimension = dimension
        self.persist_directory = persist_directory or settings.chroma_persist_dir
        # Resolve to absolute path
        self.persist_directory = str(Path(self.persist_directory).resolve())
        self.collection_name = collection_name
        
        # Ensure directory exists
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        
        # Initialize ChromaDB client
        self._client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=ChromaSettings(
                anonymized_telemetry=False,
            ),
        )
        
        # Get or create collection
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},  # Use cosine similarity
        )
        
        logger.info(
            f"Connected to ChromaDB collection: {self.collection_name} "
            f"at {self.persist_directory}"
        )
    
    def upsert(
        self,
        documents: List[ResumeDocument],
        batch_size: int = 100,
    ) -> int:
        """
        Upsert documents into ChromaDB.
        
        Args:
            documents: Documents with embeddings
            batch_size: Batch size for upsert
            
        Returns:
            int: Number of documents upserted
        """
        if not documents:
            return 0
        
        ids = []
        embeddings = []
        metadatas = []
        documents_text = []
        
        for doc in documents:
            if doc.dense_vector is None:
                logger.warning(f"Skipping doc without embeddings: {doc.resume_id}")
                continue
            
            ids.append(doc.resume_id)
            embeddings.append(doc.dense_vector)
            documents_text.append(doc.content[:5000])  # ChromaDB can store more
            
            # Flatten metadata (ChromaDB requires simple types)
            metadatas.append({
                "resume_id": doc.resume_id,
                "filename": doc.filename,
                "skills": ", ".join(doc.skills[:30]),  # Flatten to string
                "roles": ", ".join(doc.roles[:10]),
                "companies": ", ".join(doc.companies[:10]),
            })
        
        # Upsert in batches
        upserted = 0
        for i in range(0, len(ids), batch_size):
            end = min(i + batch_size, len(ids))
            
            self._collection.upsert(
                ids=ids[i:end],
                embeddings=embeddings[i:end],
                metadatas=metadatas[i:end],
                documents=documents_text[i:end],
            )
            upserted += end - i
            logger.debug(f"Upserted batch: {upserted}/{len(ids)}")
        
        logger.info(f"Upserted {upserted} documents to ChromaDB")
        return upserted
    
    def query(
        self,
        dense_vector: List[float],
        sparse_vector: Optional[Dict[str, Any]] = None,  # Not used in Chroma
        top_k: int = 10,
        alpha: float = 0.5,  # Not used in Chroma
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """
        Query ChromaDB (dense search only).
        
        Note: ChromaDB doesn't support hybrid sparse+dense search.
        sparse_vector and alpha are ignored.
        
        Args:
            dense_vector: Dense embedding vector
            sparse_vector: Ignored (not supported)
            top_k: Number of results
            alpha: Ignored (not supported)
            filter_dict: Metadata filters (uses ChromaDB where clause)
            
        Returns:
            List[SearchResult]: Ranked results
        """
        query_params = {
            "query_embeddings": [dense_vector],
            "n_results": top_k,
            "include": ["metadatas", "documents", "distances"],
        }
        
        if filter_dict:
            # Convert to ChromaDB where clause format
            query_params["where"] = filter_dict
        
        try:
            response = self._collection.query(**query_params)
        except Exception as e:
            raise VectorStoreError(
                "ChromaDB query failed",
                details={"error": str(e)}
            )
        
        # Convert to SearchResult objects
        results = []
        
        ids = response.get("ids", [[]])[0]
        distances = response.get("distances", [[]])[0]
        metadatas = response.get("metadatas", [[]])[0]
        documents = response.get("documents", [[]])[0]
        
        for i, doc_id in enumerate(ids):
            metadata = metadatas[i] if i < len(metadatas) else {}
            document = documents[i] if i < len(documents) else ""
            
            # Convert distance to similarity score (cosine distance)
            distance = distances[i] if i < len(distances) else 0
            score = 1 - distance  # Cosine similarity
            
            # Parse skills/roles back from comma-separated strings
            skills = metadata.get("skills", "").split(", ") if metadata.get("skills") else []
            roles = metadata.get("roles", "").split(", ") if metadata.get("roles") else []
            companies = metadata.get("companies", "").split(", ") if metadata.get("companies") else []
            
            result = SearchResult(
                resume_id=doc_id,
                filename=metadata.get("filename", ""),
                score=float(score),
                preview=document[:500] if document else "",
                skills=skills,
                roles=roles,
                companies=companies,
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
            self._collection.delete(ids=ids)
            logger.info(f"Deleted {len(ids)} documents from ChromaDB")
            return True
        except Exception as e:
            logger.error(f"Failed to delete documents: {e}")
            return False
    
    def delete_all(self) -> bool:
        """
        Delete all documents by recreating collection.
        
        Returns:
            bool: True if successful
        """
        try:
            self._client.delete_collection(self.collection_name)
            self._collection = self._client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info("Deleted all documents from ChromaDB")
            return True
        except Exception as e:
            logger.error(f"Failed to delete all: {e}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get collection statistics.
        
        Returns:
            Dict with collection stats
        """
        count = self._collection.count()
        return {
            "collection_name": self.collection_name,
            "total_count": count,
            "persist_directory": self.persist_directory,
        }
