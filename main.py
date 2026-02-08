"""
TalentMatch - Main Entry Point
==============================
Complete pipeline for resume ingestion and retrieval.
"""

import logging
from pathlib import Path
from typing import List, Optional

from talentmatch.config import settings
from talentmatch.core.models import ResumeDocument, SearchResult
from talentmatch.ingestion import IngestionPipeline
from talentmatch.vectorstore import EmbeddingManager, PineconeStore
from talentmatch.vectorstore.chroma_store import ChromaStore
from talentmatch.retrieval import RetrievalPipeline

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class TalentMatch:
    """
    Main TalentMatch application class.
    
    Provides high-level API for:
        - Ingesting resumes from files or directories
        - Searching for candidates matching job descriptions
    
    Usage:
        tm = TalentMatch()
        
        # Ingest resumes
        tm.ingest_folder("./data/resumes")
        
        # Search
        results = tm.search("Senior Python developer with AWS experience")
        for r in results:
            print(f"{r.resume_id}: {r.score:.2f}")
    """
    
    def __init__(
        self,
        use_query_expansion: bool = True,
        use_reranking: bool = True,
    ):
        """
        Initialize TalentMatch.
        
        Args:
            use_query_expansion: Enable LLM query expansion
            use_reranking: Enable cross-encoder reranking
        """
        logger.info("Initializing TalentMatch...")
        
        # Ensure directories exist
        settings.ensure_directories()
        
        # Initialize components
        self.ingestion = IngestionPipeline()
        self.embedding_manager = EmbeddingManager()
        
        # Vector store - select based on config
        if settings.vector_store_type == "chroma":
            self.vector_store = ChromaStore(
                dimension=self.embedding_manager.dimension,
            )
            logger.info("Using ChromaDB vector store")
        else:
            self.vector_store = PineconeStore(
                dimension=self.embedding_manager.dimension,
            )
            logger.info("Using Pinecone vector store")
        
        # Retrieval pipeline
        self.retrieval = RetrievalPipeline(
            vector_store=self.vector_store,
            embedding_manager=self.embedding_manager,
            use_query_expansion=use_query_expansion,
            use_reranking=use_reranking,
        )
        
        logger.info("TalentMatch initialized successfully")
    
    def ingest_folder(
        self,
        folder_path: str,
        skip_errors: bool = True,
    ) -> int:
        """
        Ingest all resumes from a folder.
        
        Args:
            folder_path: Path to folder containing resumes
            skip_errors: Continue on errors
            
        Returns:
            int: Number of resumes ingested
        """
        logger.info(f"Starting ingestion from: {folder_path}")
        
        # Load and parse
        documents = self.ingestion.ingest_folder(
            folder_path,
            skip_errors=skip_errors,
        )
        
        if not documents:
            logger.warning("No documents ingested")
            return 0
        
        # Generate embeddings
        logger.info("Generating embeddings...")
        documents = self.embedding_manager.encode_documents(
            documents,
            fit_tfidf=True,
        )
        
        # Upsert to vector store
        logger.info("Upserting to vector store...")
        count = self.vector_store.upsert(documents)
        
        logger.info(f"Successfully ingested {count} resumes")
        return count
    
    def ingest_file(
        self,
        file_path: str,
    ) -> ResumeDocument:
        """
        Ingest a single resume file.
        
        Args:
            file_path: Path to resume file
            
        Returns:
            ResumeDocument: Ingested document
        """
        logger.info(f"Ingesting file: {file_path}")
        
        # Load and parse
        document = self.ingestion.ingest_file(file_path)
        
        # Generate embeddings (don't refit TF-IDF for single doc)
        documents = self.embedding_manager.encode_documents(
            [document],
            fit_tfidf=False,
        )
        
        # Upsert
        self.vector_store.upsert(documents)
        
        logger.info(f"Successfully ingested: {document.resume_id}")
        return documents[0]
    
    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[SearchResult]:
        """
        Search for candidates matching the query.
        
        Args:
            query: Job description or search query
            top_k: Number of results to return
            
        Returns:
            List[SearchResult]: Ranked candidates
        """
        logger.info(f"Searching: {query[:100]}...")
        
        results = self.retrieval.search(
            query=query,
            rerank_top_k=top_k,
        )
        
        logger.info(f"Found {len(results)} matching candidates")
        return results
    
    def get_stats(self) -> dict:
        """Get system statistics."""
        return {
            "vector_store": self.vector_store.get_stats(),
            "ingestion": self.ingestion.stats,
            "retrieval": self.retrieval.get_stats(),
        }


def main():
    """Example usage of TalentMatch."""
    print("=" * 60)
    print("TalentMatch - Intelligent Candidate Matching System")
    print("=" * 60)
    
    # Initialize
    tm = TalentMatch()
    
    # Show stats
    stats = tm.get_stats()
    print(f"\nVector store: {stats['vector_store']['total_count']} documents")
    
    # Example search
    query = "Senior Financial Analyst with budget management experience"
    print(f"\nSearching: {query}")
    print("-" * 40)
    
    results = tm.search(query, top_k=5)
    
    for i, result in enumerate(results, 1):
        print(f"\n{i}. {result.resume_id}")
        print(f"   Score: {result.score:.3f}")
        if result.rerank_score:
            print(f"   Rerank Score: {result.rerank_score:.3f}")
        print(f"   Skills: {', '.join(result.skills[:5])}")


if __name__ == "__main__":
    main()
