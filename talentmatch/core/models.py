"""
TalentMatch Data Models
=======================
Pydantic models for structured data representation.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime


# =============================================================================
# Resume Parsing Models
# =============================================================================

class Experience(BaseModel):
    """Work experience entry."""
    title: str = Field(default="", description="Job title")
    company: str = Field(default="", description="Company name")
    location: str = Field(default="", description="Job location")
    start_date: str = Field(default="", description="Start date")
    end_date: str = Field(default="", description="End date or 'Present'")
    description: str = Field(default="", description="Role description")
    skills: List[str] = Field(default_factory=list, description="Skills used in role")


class Education(BaseModel):
    """Education entry."""
    degree: str = Field(default="", description="Degree obtained")
    institution: str = Field(default="", description="Institution name")
    year: str = Field(default="", description="Graduation year")
    field: str = Field(default="", description="Field of study")


class Project(BaseModel):
    """Project entry."""
    name: str = Field(default="", description="Project name")
    description: str = Field(default="", description="Project description")
    skills: List[str] = Field(default_factory=list, description="Technologies used")


class ParsedResume(BaseModel):
    """
    Structured resume data extracted by LLM.
    
    This is the output of the resume parsing step.
    """
    summary: str = Field(
        default="",
        description="Professional summary of the candidate"
    )
    skills: List[str] = Field(
        default_factory=list,
        description="List of skills"
    )
    experiences: List[Experience] = Field(
        default_factory=list,
        description="Work experience history"
    )
    education: List[Education] = Field(
        default_factory=list,
        description="Education history"
    )
    projects: List[Project] = Field(
        default_factory=list,
        description="Notable projects"
    )
    certifications: List[str] = Field(
        default_factory=list,
        description="Professional certifications"
    )
    
    def to_embedding_text(self) -> str:
        """
        Convert parsed resume to text for embedding.
        
        Returns:
            str: Text representation for vector embedding
        """
        parts = []
        
        if self.summary:
            parts.append(f"Summary: {self.summary}")
        
        if self.skills:
            parts.append(f"Skills: {', '.join(self.skills)}")
        
        # Add role titles and companies
        roles = [exp.title for exp in self.experiences if exp.title]
        if roles:
            parts.append(f"Roles: {', '.join(roles)}")
        
        return "\n".join(parts)
    
    def get_all_skills(self) -> List[str]:
        """Get all skills including those from experiences and projects."""
        all_skills = set(self.skills)
        
        for exp in self.experiences:
            all_skills.update(exp.skills)
        
        for proj in self.projects:
            all_skills.update(proj.skills)
        
        return sorted(all_skills)


# =============================================================================
# Document Models
# =============================================================================

class ResumeDocument(BaseModel):
    """
    Resume document with embeddings and metadata.
    
    Used for storing in vector database.
    """
    resume_id: str = Field(..., description="Unique resume identifier")
    filename: str = Field(..., description="Original filename")
    content: str = Field(..., description="Text content for embedding")
    parsed_data: ParsedResume = Field(..., description="Structured resume data")
    
    # Computed fields for search
    skills: List[str] = Field(default_factory=list, description="Extracted skills")
    roles: List[str] = Field(default_factory=list, description="Job titles held")
    companies: List[str] = Field(default_factory=list, description="Companies worked at")
    
    # Embeddings (populated after encoding)
    dense_vector: Optional[List[float]] = Field(
        default=None,
        description="Dense embedding vector"
    )
    sparse_vector: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Sparse TF-IDF vector"
    )
    
    # Metadata
    created_at: datetime = Field(
        default_factory=datetime.now,
        description="Document creation timestamp"
    )
    
    @classmethod
    def from_parsed_resume(
        cls,
        resume_id: str,
        filename: str,
        parsed: ParsedResume
    ) -> "ResumeDocument":
        """
        Create ResumeDocument from ParsedResume.
        
        Args:
            resume_id: Unique identifier
            filename: Original filename
            parsed: Parsed resume data
            
        Returns:
            ResumeDocument: Document ready for embedding
        """
        return cls(
            resume_id=resume_id,
            filename=filename,
            content=parsed.to_embedding_text(),
            parsed_data=parsed,
            skills=parsed.get_all_skills(),
            roles=[exp.title for exp in parsed.experiences if exp.title],
            companies=[exp.company for exp in parsed.experiences if exp.company],
        )


# =============================================================================
# Search Models
# =============================================================================

class SearchQuery(BaseModel):
    """Search query with optional expansion."""
    original_query: str = Field(..., description="Original user query")
    expanded_queries: List[str] = Field(
        default_factory=list,
        description="LLM-expanded query variations"
    )
    
    def get_combined_query(self) -> str:
        """Get combined query text for embedding."""
        all_queries = [self.original_query] + self.expanded_queries
        return "\n".join(all_queries)


class SearchResult(BaseModel):
    """Individual search result."""
    resume_id: str = Field(..., description="Resume identifier")
    filename: str = Field(default="", description="Resume filename")
    score: float = Field(..., description="Retrieval score")
    rerank_score: Optional[float] = Field(
        default=None,
        description="Cross-encoder rerank score"
    )
    preview: str = Field(default="", description="Text preview snippet")
    skills: List[str] = Field(default_factory=list, description="Candidate skills")
    roles: List[str] = Field(default_factory=list, description="Candidate roles")
    companies: List[str] = Field(default_factory=list, description="Companies")
    
    # Full metadata from vector store
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Full metadata from retrieval"
    )


class MatchResult(BaseModel):
    """
    Final matching result with LLM analysis.
    
    Used in Phase 2 for structured output.
    """
    resume_id: str = Field(..., description="Resume identifier")
    filename: Optional[str] = Field(None, description="Resume filename")
    link: Optional[str] = Field(None, description="Path to resume file")
    jd_relevance: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Relevance score (0-1)"
    )
    profile_summary: str = Field(
        ...,
        description="2-4 line summary of candidate fit"
    )
    key_skills: List[str] = Field(
        default_factory=list,
        description="Key matching skills"
    )
    risks_or_flags: List[str] = Field(
        default_factory=list,
        description="Potential risks or gaps"
    )
