"""
TalentMatch Document Loaders
============================
Load documents from various file formats (PDF, DOCX, TXT).
"""

import logging
from pathlib import Path
from typing import List, Optional, Union

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)
from langchain_core.documents import Document

from talentmatch.core.exceptions import IngestionError

logger = logging.getLogger(__name__)


class DocumentLoader:
    """
    Unified document loader supporting multiple file formats.
    
    Supported formats:
        - PDF (.pdf)
        - Word Documents (.docx)
        - Text Files (.txt)
    
    Usage:
        loader = DocumentLoader()
        text = loader.load_file("resume.pdf")
        
        # Or load all files from a directory
        documents = loader.load_directory("./resumes/")
    """
    
    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}
    
    def __init__(self):
        """Initialize the document loader."""
        self._loader_map = {
            ".pdf": self._load_pdf,
            ".docx": self._load_docx,
            ".txt": self._load_txt,
        }
    
    def load_file(self, file_path: Union[str, Path]) -> str:
        """
        Load a single file and return its text content.
        
        Args:
            file_path: Path to the file
            
        Returns:
            str: Extracted text content
            
        Raises:
            IngestionError: If file cannot be loaded
        """
        path = Path(file_path)
        
        if not path.exists():
            raise IngestionError(
                f"File not found: {path}",
                details={"path": str(path)}
            )
        
        suffix = path.suffix.lower()
        
        if suffix not in self.SUPPORTED_EXTENSIONS:
            raise IngestionError(
                f"Unsupported file format: {suffix}",
                details={
                    "path": str(path),
                    "supported": list(self.SUPPORTED_EXTENSIONS)
                }
            )
        
        try:
            loader_func = self._loader_map[suffix]
            text = loader_func(path)
            logger.info(f"Loaded file: {path.name} ({len(text)} chars)")
            return text
            
        except Exception as e:
            raise IngestionError(
                f"Failed to load file: {path.name}",
                details={"path": str(path), "error": str(e)}
            )
    
    def load_directory(
        self,
        directory_path: Union[str, Path],
        recursive: bool = False
    ) -> List[dict]:
        """
        Load all supported files from a directory.
        
        Args:
            directory_path: Path to directory
            recursive: Whether to search subdirectories
            
        Returns:
            List[dict]: List of dicts with 'filename', 'path', 'content'
            
        Raises:
            IngestionError: If directory doesn't exist
        """
        dir_path = Path(directory_path)
        
        if not dir_path.exists():
            raise IngestionError(
                f"Directory not found: {dir_path}",
                details={"path": str(dir_path)}
            )
        
        if not dir_path.is_dir():
            raise IngestionError(
                f"Path is not a directory: {dir_path}",
                details={"path": str(dir_path)}
            )
        
        # Find all supported files
        pattern = "**/*" if recursive else "*"
        files = []
        
        for ext in self.SUPPORTED_EXTENSIONS:
            files.extend(dir_path.glob(f"{pattern}{ext}"))
        
        # Sort for consistent ordering
        files = sorted(files)
        
        logger.info(f"Found {len(files)} files in {dir_path}")
        
        # Load each file
        documents = []
        for file_path in files:
            try:
                content = self.load_file(file_path)
                documents.append({
                    "filename": file_path.name,
                    "path": str(file_path),
                    "content": content,
                })
            except IngestionError as e:
                logger.warning(f"Skipping file due to error: {e}")
                continue
        
        logger.info(f"Successfully loaded {len(documents)} documents")
        return documents
    
    def _load_pdf(self, path: Path) -> str:
        """Load PDF file using PyPDFLoader."""
        loader = PyPDFLoader(str(path))
        docs = loader.load()
        return "\n".join(doc.page_content for doc in docs)
    
    def _load_docx(self, path: Path) -> str:
        """Load DOCX file using Docx2txtLoader."""
        loader = Docx2txtLoader(str(path))
        docs = loader.load()
        return "\n".join(doc.page_content for doc in docs)
    
    def _load_txt(self, path: Path) -> str:
        """Load plain text file."""
        loader = TextLoader(str(path), encoding="utf-8")
        docs = loader.load()
        return "\n".join(doc.page_content for doc in docs)
    
    @classmethod
    def is_supported(cls, file_path: Union[str, Path]) -> bool:
        """
        Check if a file format is supported.
        
        Args:
            file_path: Path to check
            
        Returns:
            bool: True if file format is supported
        """
        suffix = Path(file_path).suffix.lower()
        return suffix in cls.SUPPORTED_EXTENSIONS
