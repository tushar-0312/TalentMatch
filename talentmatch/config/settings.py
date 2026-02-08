"""
TalentMatch Configuration Module
================================
Centralized configuration using Pydantic Settings.
All settings are loaded from environment variables or .env file.
"""

from pathlib import Path
from typing import Literal, Optional
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.
    
    Usage:
        from talentmatch.config import settings
        print(settings.google_api_key)
    """
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )
    
    # -------------------------------------------------------------------------
    # LLM Provider Keys
    # -------------------------------------------------------------------------
    google_api_key: str = Field(
        default="",
        description="Google Gemini API key"
    )
    groq_api_key: str = Field(
        default="",
        description="Groq API key (fallback)"
    )
    
    # -------------------------------------------------------------------------
    # Vector Store Configuration
    # -------------------------------------------------------------------------
    vector_store_type: Literal["pinecone", "chroma"] = Field(
        default="pinecone",
        description="Which vector store to use"
    )
    
    # Pinecone settings
    pinecone_api_key: str = Field(
        default="",
        description="Pinecone API key"
    )
    pinecone_index_name: str = Field(
        default="talentmatch-resumes",
        description="Pinecone index name"
    )
    pinecone_cloud: str = Field(
        default="aws",
        description="Pinecone cloud provider"
    )
    pinecone_region: str = Field(
        default="us-east-1",
        description="Pinecone region"
    )
    
    # ChromaDB settings (local alternative)
    chroma_persist_dir: str = Field(
        default="./data/chroma_db",
        description="ChromaDB persistence directory"
    )
    
    # -------------------------------------------------------------------------
    # Embedding Configuration
    # -------------------------------------------------------------------------
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="HuggingFace embedding model name"
    )
    embedding_dimension: int = Field(
        default=384,
        description="Embedding vector dimension"
    )
    
    # -------------------------------------------------------------------------
    # LLM Configuration
    # -------------------------------------------------------------------------
    llm_model: str = Field(
        default="gemini-2.0-flash",
        description="Primary LLM model name"
    )
    llm_temperature: float = Field(
        default=0.1,
        description="LLM temperature for generation"
    )
    llm_max_tokens: int = Field(
        default=4096,
        description="Maximum tokens for LLM response"
    )
    
    # Fallback LLM (Groq)
    fallback_llm_model: str = Field(
        default="llama-3.3-70b-versatile",
        description="Fallback LLM model (Groq)"
    )
    
    # -------------------------------------------------------------------------
    # Retrieval Configuration
    # -------------------------------------------------------------------------
    retrieval_alpha: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Hybrid search alpha (0=dense, 1=sparse)"
    )
    top_k: int = Field(
        default=10,
        description="Number of documents to retrieve"
    )
    rerank_top_k: int = Field(
        default=5,
        description="Number of documents after reranking"
    )
    rerank_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Cross-encoder model for reranking"
    )
    
    # -------------------------------------------------------------------------
    # Paths
    # -------------------------------------------------------------------------
    resume_dir: str = Field(
        default="./data/resumes",
        description="Directory containing resume files"
    )
    job_desc_dir: str = Field(
        default="./data/job_descriptions",
        description="Directory containing job descriptions"
    )
    artifacts_dir: str = Field(
        default="./artifacts",
        description="Directory for saved artifacts"
    )
    
    # -------------------------------------------------------------------------
    # Logging
    # -------------------------------------------------------------------------
    log_level: str = Field(
        default="INFO",
        description="Logging level"
    )
    
    # -------------------------------------------------------------------------
    # Helper Properties
    # -------------------------------------------------------------------------
    @property
    def resume_path(self) -> Path:
        """Get resume directory as Path object."""
        return Path(self.resume_dir)
    
    @property
    def artifacts_path(self) -> Path:
        """Get artifacts directory as Path object."""
        return Path(self.artifacts_dir)
    
    @property
    def tfidf_vectorizer_path(self) -> Path:
        """Get path to saved TF-IDF vectorizer."""
        return self.artifacts_path / "tfidf_vectorizer.pkl"
    
    def ensure_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        self.resume_path.mkdir(parents=True, exist_ok=True)
        self.artifacts_path.mkdir(parents=True, exist_ok=True)
        Path(self.job_desc_dir).mkdir(parents=True, exist_ok=True)


@lru_cache()
def get_settings() -> Settings:
    """
    Get cached settings instance.
    
    Returns:
        Settings: Application settings
    """
    return Settings()


# Global settings instance for easy import
settings = get_settings()
