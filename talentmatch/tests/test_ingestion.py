"""
TalentMatch Ingestion Tests
===========================
Unit tests for document loading and parsing.
"""

import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from talentmatch.core.models import ParsedResume, ResumeDocument
from talentmatch.core.exceptions import IngestionError, ParsingError
from talentmatch.ingestion.loaders import DocumentLoader
from talentmatch.ingestion.parsers import ResumeParser
from talentmatch.ingestion.pipeline import IngestionPipeline


# =============================================================================
# DocumentLoader Tests
# =============================================================================

class TestDocumentLoader:
    """Tests for DocumentLoader class."""
    
    def test_is_supported_pdf(self):
        """Test PDF file is recognized as supported."""
        assert DocumentLoader.is_supported("resume.pdf") is True
        assert DocumentLoader.is_supported("test.PDF") is True
    
    def test_is_supported_docx(self):
        """Test DOCX file is recognized as supported."""
        assert DocumentLoader.is_supported("resume.docx") is True
    
    def test_is_supported_txt(self):
        """Test TXT file is recognized as supported."""
        assert DocumentLoader.is_supported("resume.txt") is True
    
    def test_is_not_supported_other(self):
        """Test unsupported formats are rejected."""
        assert DocumentLoader.is_supported("image.png") is False
        assert DocumentLoader.is_supported("data.csv") is False
        assert DocumentLoader.is_supported("script.py") is False
    
    def test_load_file_not_found(self):
        """Test loading non-existent file raises error."""
        loader = DocumentLoader()
        
        with pytest.raises(IngestionError) as excinfo:
            loader.load_file("nonexistent_file.pdf")
        
        assert "File not found" in str(excinfo.value)
    
    def test_load_unsupported_format(self, tmp_path):
        """Test loading unsupported format raises error."""
        # Create a test file with unsupported extension
        test_file = tmp_path / "data.csv"
        test_file.write_text("test,data")
        
        loader = DocumentLoader()
        
        with pytest.raises(IngestionError) as excinfo:
            loader.load_file(test_file)
        
        assert "Unsupported file format" in str(excinfo.value)
    
    def test_load_directory_not_found(self):
        """Test loading from non-existent directory raises error."""
        loader = DocumentLoader()
        
        with pytest.raises(IngestionError) as excinfo:
            loader.load_directory("nonexistent_directory")
        
        assert "Directory not found" in str(excinfo.value)


# =============================================================================
# ResumeParser Tests
# =============================================================================

class TestResumeParser:
    """Tests for ResumeParser class."""
    
    def test_parse_empty_text_raises_error(self):
        """Test parsing empty text raises error."""
        # Mock LLMs to avoid API calls in tests
        with patch.object(ResumeParser, '_init_llms'):
            parser = ResumeParser()
            parser._primary_llm = None
            parser._fallback_llm = None
            
            with pytest.raises(ParsingError) as excinfo:
                parser.parse("")
            
            assert "Empty resume text" in str(excinfo.value)
    
    def test_clean_json_response_removes_markdown(self):
        """Test markdown code blocks are removed from response."""
        with patch.object(ResumeParser, '_init_llms'):
            parser = ResumeParser()
            
            # Test removing ```json wrapper
            input_text = '```json\n{"key": "value"}\n```'
            result = parser._clean_json_response(input_text)
            assert result == '{"key": "value"}'
            
            # Test removing ``` wrapper
            input_text = '```\n{"key": "value"}\n```'
            result = parser._clean_json_response(input_text)
            assert result == '{"key": "value"}'
    
    def test_is_available_no_llms(self):
        """Test is_available returns False when no LLMs configured."""
        with patch.object(ResumeParser, '_init_llms'):
            parser = ResumeParser()
            parser._primary_llm = None
            parser._fallback_llm = None
            
            assert parser.is_available is False
    
    def test_is_available_with_primary(self):
        """Test is_available returns True with primary LLM."""
        with patch.object(ResumeParser, '_init_llms'):
            parser = ResumeParser()
            parser._primary_llm = Mock()
            parser._fallback_llm = None
            
            assert parser.is_available is True


# =============================================================================
# ParsedResume Tests
# =============================================================================

class TestParsedResume:
    """Tests for ParsedResume model."""
    
    def test_to_embedding_text_with_all_fields(self):
        """Test embedding text generation with all fields."""
        resume = ParsedResume(
            summary="Experienced Python developer",
            skills=["Python", "JavaScript", "AWS"],
            experiences=[
                {"title": "Senior Developer", "company": "TechCorp"},
                {"title": "Developer", "company": "StartupInc"},
            ],
        )
        
        text = resume.to_embedding_text()
        
        assert "Summary: Experienced Python developer" in text
        assert "Skills: Python, JavaScript, AWS" in text
        assert "Roles: Senior Developer, Developer" in text
    
    def test_to_embedding_text_empty_resume(self):
        """Test embedding text with empty resume."""
        resume = ParsedResume()
        text = resume.to_embedding_text()
        
        assert text == ""
    
    def test_get_all_skills_aggregates_from_all_sources(self):
        """Test skills are aggregated from all sources."""
        resume = ParsedResume(
            skills=["Python", "SQL"],
            experiences=[
                {"skills": ["AWS", "Docker"]},
            ],
            projects=[
                {"skills": ["React", "Python"]},  # Python is duplicate
            ],
        )
        
        all_skills = resume.get_all_skills()
        
        assert "Python" in all_skills
        assert "SQL" in all_skills
        assert "AWS" in all_skills
        assert "Docker" in all_skills
        assert "React" in all_skills
        # Should be deduplicated
        assert len([s for s in all_skills if s == "Python"]) == 1


# =============================================================================
# ResumeDocument Tests
# =============================================================================

class TestResumeDocument:
    """Tests for ResumeDocument model."""
    
    def test_from_parsed_resume(self):
        """Test creating ResumeDocument from ParsedResume."""
        parsed = ParsedResume(
            summary="Test summary",
            skills=["Python", "JavaScript"],
            experiences=[
                {"title": "Developer", "company": "TechCorp"},
            ],
        )
        
        doc = ResumeDocument.from_parsed_resume(
            resume_id="test_123",
            filename="test_resume.pdf",
            parsed=parsed,
        )
        
        assert doc.resume_id == "test_123"
        assert doc.filename == "test_resume.pdf"
        assert "Python" in doc.skills
        assert "Developer" in doc.roles
        assert "TechCorp" in doc.companies


# =============================================================================
# IngestionPipeline Tests
# =============================================================================

class TestIngestionPipeline:
    """Tests for IngestionPipeline class."""
    
    def test_ingest_text_creates_document(self):
        """Test ingesting text creates proper document."""
        # Mock the parser
        mock_parser = Mock()
        mock_parser.parse.return_value = ParsedResume(
            summary="Test candidate",
            skills=["Python"],
        )
        
        pipeline = IngestionPipeline(parser=mock_parser)
        
        doc = pipeline.ingest_text(
            text="John Doe, Python Developer",
            resume_id="test_001",
            filename="uploaded.pdf",
        )
        
        assert doc.resume_id == "test_001"
        assert doc.filename == "uploaded.pdf"
        assert "Python" in doc.skills
        mock_parser.parse.assert_called_once()
    
    def test_stats_tracking(self):
        """Test statistics are tracked correctly."""
        pipeline = IngestionPipeline()
        
        # Initial stats
        assert pipeline.stats == {"loaded": 0, "parsed": 0, "failed": 0}
        
        # Reset stats
        pipeline._stats["loaded"] = 5
        pipeline.reset_stats()
        assert pipeline.stats == {"loaded": 0, "parsed": 0, "failed": 0}


# =============================================================================
# Run Tests
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
