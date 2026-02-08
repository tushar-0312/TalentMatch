"""
TalentMatch Custom Exceptions
=============================
Hierarchical exception classes for better error handling.
"""


class TalentMatchError(Exception):
    """Base exception for all TalentMatch errors."""
    
    def __init__(self, message: str, details: dict = None):
        self.message = message
        self.details = details or {}
        super().__init__(self.message)
    
    def __str__(self) -> str:
        if self.details:
            return f"{self.message} | Details: {self.details}"
        return self.message


class ConfigurationError(TalentMatchError):
    """Raised when configuration is invalid or missing."""
    pass


class IngestionError(TalentMatchError):
    """Raised when document ingestion fails."""
    pass


class ParsingError(TalentMatchError):
    """Raised when resume parsing fails."""
    pass


class VectorStoreError(TalentMatchError):
    """Raised when vector store operations fail."""
    pass


class RetrievalError(TalentMatchError):
    """Raised when retrieval operations fail."""
    pass


class LLMError(TalentMatchError):
    """Raised when LLM calls fail."""
    
    def __init__(self, message: str, provider: str = None, details: dict = None):
        self.provider = provider
        super().__init__(message, details)
    
    def __str__(self) -> str:
        base = super().__str__()
        if self.provider:
            return f"[{self.provider}] {base}"
        return base
