"""
TalentMatch Embedding Manager
=============================
Handles dense and sparse embeddings for hybrid search.
"""

import logging
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from talentmatch.config import settings
from talentmatch.core.models import ResumeDocument
from talentmatch.core.exceptions import VectorStoreError

logger = logging.getLogger(__name__)


class EmbeddingManager:
    """
    Manages both dense and sparse embeddings.
    
    Dense: SentenceTransformer models (semantic embeddings)
    Sparse: TF-IDF vectorizer (keyword matching)
    
    Usage:
        manager = EmbeddingManager()
        
        # Encode documents
        documents = manager.encode_documents(docs)
        
        # Encode query
        dense, sparse = manager.encode_query("financial analyst")
    """
    
    def __init__(
        self,
        dense_model_name: Optional[str] = None,
        tfidf_path: Optional[Path] = None,
    ):
        """
        Initialize the embedding manager.
        
        Args:
            dense_model_name: HuggingFace model name (uses config if None)
            tfidf_path: Path to saved TF-IDF vectorizer
        """
        self.dense_model_name = dense_model_name or settings.embedding_model
        self.tfidf_path = tfidf_path or settings.tfidf_vectorizer_path
        
        # Initialize models
        self._dense_model: Optional[SentenceTransformer] = None
        self._tfidf_vectorizer: Optional[TfidfVectorizer] = None
        
        self._init_dense_model()
        self._load_tfidf_if_exists()
    
    def _init_dense_model(self) -> None:
        """Initialize the dense embedding model."""
        try:
            self._dense_model = SentenceTransformer(self.dense_model_name)
            logger.info(f"Loaded dense model: {self.dense_model_name}")
        except Exception as e:
            raise VectorStoreError(
                f"Failed to load embedding model: {self.dense_model_name}",
                details={"error": str(e)}
            )
    
    def _load_tfidf_if_exists(self) -> None:
        """Load TF-IDF vectorizer if it exists."""
        if self.tfidf_path.exists():
            try:
                with open(self.tfidf_path, "rb") as f:
                    self._tfidf_vectorizer = pickle.load(f)
                logger.info(f"Loaded TF-IDF vectorizer from {self.tfidf_path}")
            except Exception as e:
                logger.warning(f"Failed to load TF-IDF: {e}")
    
    def encode_documents(
        self,
        documents: List[ResumeDocument],
        fit_tfidf: bool = True,
    ) -> List[ResumeDocument]:
        """
        Encode documents with dense and sparse vectors.
        
        Args:
            documents: List of ResumeDocument to encode
            fit_tfidf: Whether to fit TF-IDF on this corpus
            
        Returns:
            List[ResumeDocument]: Documents with embeddings populated
        """
        if not documents:
            return []
        
        # Extract text content
        corpus = [doc.content for doc in documents]
        
        # Generate dense embeddings
        logger.info(f"Generating dense embeddings for {len(corpus)} documents")
        dense_vectors = self._dense_model.encode(
            corpus,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        
        # Generate sparse embeddings (TF-IDF)
        if fit_tfidf:
            logger.info("Fitting TF-IDF vectorizer")
            self._tfidf_vectorizer = TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                min_df=1,
                max_features=10000,
            )
            tfidf_matrix = self._tfidf_vectorizer.fit_transform(corpus)
            self._save_tfidf()
        else:
            if self._tfidf_vectorizer is None:
                raise VectorStoreError(
                    "TF-IDF vectorizer not fitted. Set fit_tfidf=True"
                )
            tfidf_matrix = self._tfidf_vectorizer.transform(corpus)
        
        # Populate documents with embeddings
        for i, doc in enumerate(documents):
            doc.dense_vector = dense_vectors[i].tolist()
            doc.sparse_vector = self._csr_to_sparse_dict(tfidf_matrix[i])
        
        logger.info(f"Encoded {len(documents)} documents")
        return documents
    
    def encode_query(
        self,
        query: str,
        alpha: float = 0.5,
    ) -> Tuple[List[float], Optional[Dict[str, Any]]]:
        """
        Encode a query for hybrid search.
        
        Args:
            query: Query text
            alpha: Weight for sparse (0=dense only, 1=sparse only)
            
        Returns:
            Tuple of (dense_vector, sparse_vector)
        """
        # Dense embedding
        dense = self._dense_model.encode(
            [query],
            normalize_embeddings=True,
        )[0]
        
        # Apply alpha weighting to dense
        dense_weighted = (np.asarray(dense, dtype=float) * (1.0 - alpha)).tolist()
        
        # Sparse embedding
        sparse_dict = None
        if self._tfidf_vectorizer is not None and alpha > 0:
            sparse_csr = self._tfidf_vectorizer.transform([query]).tocoo()
            
            if sparse_csr.nnz > 0:
                sparse_dict = {
                    "indices": sparse_csr.col.tolist(),
                    "values": (sparse_csr.data.astype(float) * alpha).tolist(),
                }
            else:
                # Empty sparse vector
                sparse_dict = {"indices": [0], "values": [0.0]}
        
        return dense_weighted, sparse_dict
    
    def _csr_to_sparse_dict(self, csr_row) -> Dict[str, Any]:
        """Convert CSR matrix row to Pinecone sparse format."""
        coo = csr_row.tocoo()
        return {
            "indices": coo.col.tolist(),
            "values": coo.data.astype(float).tolist(),
        }
    
    def _save_tfidf(self) -> None:
        """Save TF-IDF vectorizer to disk."""
        if self._tfidf_vectorizer is None:
            return
        
        # Ensure directory exists
        self.tfidf_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(self.tfidf_path, "wb") as f:
            pickle.dump(self._tfidf_vectorizer, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        logger.info(f"Saved TF-IDF vectorizer to {self.tfidf_path}")
    
    @property
    def dimension(self) -> int:
        """Get embedding dimension."""
        return self._dense_model.get_sentence_embedding_dimension()
    
    @property
    def tfidf_fitted(self) -> bool:
        """Check if TF-IDF is fitted."""
        return self._tfidf_vectorizer is not None
