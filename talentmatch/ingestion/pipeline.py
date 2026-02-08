"""
TalentMatch Ingestion Pipeline
==============================
Orchestrates the full ingestion flow: load → parse → embed → store.
"""

import logging
from pathlib import Path
from typing import List, Optional, Union
from tqdm import tqdm

from talentmatch.config import settings
from talentmatch.core.models import ParsedResume, ResumeDocument
from talentmatch.core.exceptions import IngestionError
from talentmatch.ingestion.loaders import DocumentLoader
from talentmatch.ingestion.parsers import ResumeParser

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """
    Complete ingestion pipeline for resume processing.
    
    Pipeline steps:
        1. Load documents from files
        2. Parse with LLM to extract structured data
        3. Create ResumeDocument objects ready for embedding
    
    Usage:
        pipeline = IngestionPipeline()
        
        # Ingest a single file
        doc = pipeline.ingest_file("resume.pdf")
        
        # Ingest all files in a directory
        docs = pipeline.ingest_folder("./resumes/")
    """
    
    def __init__(
        self,
        loader: Optional[DocumentLoader] = None,
        parser: Optional[ResumeParser] = None,
    ):
        """
        Initialize the ingestion pipeline.
        
        Args:
            loader: Document loader instance (creates default if None)
            parser: Resume parser instance (creates default if None)
        """
        self.loader = loader or DocumentLoader()
        self.parser = parser or ResumeParser()
        
        # Track statistics
        self._stats = {
            "loaded": 0,
            "parsed": 0,
            "failed": 0,
        }
    
    def ingest_file(
        self,
        file_path: Union[str, Path]
    ) -> ResumeDocument:
        """
        Ingest a single resume file.
        
        Args:
            file_path: Path to resume file
            
        Returns:
            ResumeDocument: Processed resume document
            
        Raises:
            IngestionError: If ingestion fails
        """
        path = Path(file_path)
        
        logger.info(f"Ingesting file: {path.name}")
        
        # Step 1: Load document
        try:
            content = self.loader.load_file(path)
            self._stats["loaded"] += 1
        except Exception as e:
            self._stats["failed"] += 1
            raise IngestionError(
                f"Failed to load file: {path.name}",
                details={"error": str(e)}
            )
        
        # Step 2: Parse with LLM
        try:
            parsed = self.parser.parse(content)
            self._stats["parsed"] += 1
        except Exception as e:
            self._stats["failed"] += 1
            raise IngestionError(
                f"Failed to parse resume: {path.name}",
                details={"error": str(e)}
            )
        
        # Step 3: Create ResumeDocument
        resume_id = path.stem  # filename without extension
        doc = ResumeDocument.from_parsed_resume(
            resume_id=resume_id,
            filename=path.name,
            parsed=parsed
        )
        
        logger.info(
            f"Successfully ingested: {path.name} "
            f"(skills: {len(doc.skills)}, roles: {len(doc.roles)})"
        )
        
        return doc
    
    def ingest_folder(
        self,
        folder_path: Union[str, Path],
        recursive: bool = False,
        show_progress: bool = True,
        skip_errors: bool = True,
    ) -> List[ResumeDocument]:
        """
        Ingest all resume files from a folder.
        
        Args:
            folder_path: Path to folder containing resumes
            recursive: Whether to search subdirectories
            show_progress: Show progress bar
            skip_errors: Continue on errors (True) or raise (False)
            
        Returns:
            List[ResumeDocument]: List of processed documents
            
        Raises:
            IngestionError: If folder doesn't exist or no files found
        """
        folder = Path(folder_path)
        
        if not folder.exists():
            raise IngestionError(
                f"Folder not found: {folder}",
                details={"path": str(folder)}
            )
        
        # Find all supported files
        files = []
        pattern = "**/*" if recursive else "*"
        
        for ext in DocumentLoader.SUPPORTED_EXTENSIONS:
            files.extend(folder.glob(f"{pattern}{ext}"))
        
        files = sorted(files)
        
        if not files:
            raise IngestionError(
                f"No supported files found in: {folder}",
                details={
                    "path": str(folder),
                    "supported": list(DocumentLoader.SUPPORTED_EXTENSIONS)
                }
            )
        
        logger.info(f"Found {len(files)} files to ingest from {folder}")
        
        # Reset stats
        self._stats = {"loaded": 0, "parsed": 0, "failed": 0}
        
        # Process files
        documents = []
        iterator = tqdm(files, desc="Ingesting resumes") if show_progress else files
        
        for file_path in iterator:
            try:
                doc = self.ingest_file(file_path)
                documents.append(doc)
                
            except IngestionError as e:
                logger.warning(f"Failed to ingest {file_path.name}: {e}")
                if not skip_errors:
                    raise
                continue
        
        # Log summary
        logger.info(
            f"Ingestion complete: {len(documents)} succeeded, "
            f"{self._stats['failed']} failed"
        )
        
        return documents
    
    def ingest_text(
        self,
        text: str,
        resume_id: str,
        filename: str = "uploaded.pdf"
    ) -> ResumeDocument:
        """
        Ingest resume from raw text (e.g., pasted or uploaded).
        
        Args:
            text: Raw resume text
            resume_id: Unique identifier for this resume
            filename: Original filename (for display)
            
        Returns:
            ResumeDocument: Processed resume document
        """
        logger.info(f"Ingesting text resume: {resume_id}")
        
        # Parse with LLM
        try:
            parsed = self.parser.parse(text)
            self._stats["parsed"] += 1
        except Exception as e:
            self._stats["failed"] += 1
            raise IngestionError(
                f"Failed to parse resume text",
                details={"resume_id": resume_id, "error": str(e)}
            )
        
        # Create document
        doc = ResumeDocument.from_parsed_resume(
            resume_id=resume_id,
            filename=filename,
            parsed=parsed
        )
        
        return doc
    
    @property
    def stats(self) -> dict:
        """Get ingestion statistics."""
        return self._stats.copy()
    
    def reset_stats(self) -> None:
        """Reset ingestion statistics."""
        self._stats = {"loaded": 0, "parsed": 0, "failed": 0}
