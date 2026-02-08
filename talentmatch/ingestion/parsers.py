"""
TalentMatch Resume Parser
=========================
LLM-based resume parsing with Groq (primary) and Gemini (fallback).
"""

import json
import logging
from typing import Optional

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from talentmatch.config import settings
from talentmatch.core.models import ParsedResume
from talentmatch.core.exceptions import ParsingError, LLMError

logger = logging.getLogger(__name__)


# Resume parsing prompt template
RESUME_PARSING_PROMPT = """
You are a strict JSON resume parser.

Return ONLY valid minified JSON. No markdown, no commentary, no code blocks.

Schema (use exactly these keys):
{{
  "summary": "string - A 2-3 sentence professional summary of the candidate's experience and expertise",
  "skills": ["string", ...],
  "experiences": [
    {{
      "title": "string",
      "company": "string",
      "location": "string",
      "start_date": "string",
      "end_date": "string",
      "description": "string",
      "skills": ["string", ...]
    }}
  ],
  "education": [
    {{
      "degree": "string",
      "institution": "string",
      "year": "string",
      "field": "string"
    }}
  ],
  "projects": [
    {{
      "name": "string",
      "description": "string",
      "skills": ["string", ...]
    }}
  ],
  "certifications": ["string", ...]
}}

If something is missing, use "" for strings or [] for arrays.

Resume:
\"\"\"
{resume_text}
\"\"\"
""".strip()


class ResumeParser:
    """
    Parse resumes into structured data using LLMs.
    
    Uses Groq as primary LLM with Gemini as fallback.
    
    Usage:
        parser = ResumeParser()
        parsed = parser.parse("John Doe, Software Engineer...")
    """
    
    def __init__(
        self,
        use_fallback: bool = False,  # Disabled to avoid Gemini rate limits
        max_retries: int = 2
    ):
        """
        Initialize the resume parser.
        
        Args:
            use_fallback: Whether to use Groq as fallback
            max_retries: Number of retry attempts per provider
        """
        self.use_fallback = use_fallback
        self.max_retries = max_retries
        
        # Initialize primary LLM (Gemini)
        self._primary_llm = None
        self._fallback_llm = None
        
        self._init_llms()
    
    def _init_llms(self) -> None:
        """Initialize LLM clients."""
        # Primary: Groq (faster, more generous rate limits)
        if settings.groq_api_key:
            try:
                self._primary_llm = ChatGroq(
                    model=settings.llm_model,
                    api_key=settings.groq_api_key,
                    temperature=settings.llm_temperature,
                )
                logger.info(f"Initialized Groq LLM: {settings.llm_model}")
            except Exception as e:
                logger.warning(f"Failed to initialize Groq: {e}")
        
        # Fallback: Gemini
        if self.use_fallback and settings.google_api_key:
            try:
                self._fallback_llm = ChatGoogleGenerativeAI(
                    model=settings.fallback_llm_model,
                    api_key=settings.google_api_key,
                    temperature=settings.llm_temperature,
                )
                logger.info(f"Initialized Gemini LLM: {settings.fallback_llm_model}")
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini: {e}")
    
    def parse(self, resume_text: str) -> ParsedResume:
        """
        Parse resume text into structured data.
        
        Args:
            resume_text: Raw resume text
            
        Returns:
            ParsedResume: Structured resume data
            
        Raises:
            ParsingError: If parsing fails with all providers
        """
        if not resume_text or not resume_text.strip():
            raise ParsingError("Empty resume text provided")
        
        # Truncate very long resumes
        text = resume_text[:12000]
        
        # Try primary LLM
        if self._primary_llm:
            try:
                result = self._call_llm(
                    self._primary_llm,
                    text,
                    provider="groq"
                )
                return result
            except LLMError as e:
                logger.warning(f"Primary LLM failed: {e}")
                if not self.use_fallback or not self._fallback_llm:
                    raise ParsingError(
                        "Resume parsing failed",
                        details={"error": str(e)}
                    )
        
        # Try fallback LLM
        if self._fallback_llm:
            try:
                result = self._call_llm(
                    self._fallback_llm,
                    text,
                    provider="gemini"
                )
                return result
            except LLMError as e:
                raise ParsingError(
                    "Resume parsing failed with all providers",
                    details={"error": str(e)}
                )
        
        raise ParsingError("No LLM available for parsing")
    
    def _call_llm(
        self,
        llm,
        resume_text: str,
        provider: str
    ) -> ParsedResume:
        """
        Call LLM and parse response.
        
        Args:
            llm: LLM client
            resume_text: Resume text
            provider: Provider name for logging
            
        Returns:
            ParsedResume: Parsed resume data
            
        Raises:
            LLMError: If LLM call fails
        """
        prompt = RESUME_PARSING_PROMPT.format(resume_text=resume_text)
        
        for attempt in range(self.max_retries):
            try:
                response = llm.invoke(prompt)
                content = getattr(response, "content", str(response))
                
                # Clean up response (remove markdown code blocks if present)
                content = self._clean_json_response(content)
                
                # Parse JSON
                data = json.loads(content)
                
                # Validate and create model
                parsed = ParsedResume(**data)
                logger.info(f"Successfully parsed resume using {provider}")
                return parsed
                
            except json.JSONDecodeError as e:
                logger.warning(
                    f"JSON parse error (attempt {attempt + 1}): {e}"
                )
                if attempt == self.max_retries - 1:
                    raise LLMError(
                        "Failed to parse LLM response as JSON",
                        provider=provider,
                        details={"response": content[:500]}
                    )
                    
            except Exception as e:
                logger.warning(
                    f"LLM call error (attempt {attempt + 1}): {e}"
                )
                if attempt == self.max_retries - 1:
                    raise LLMError(
                        f"LLM call failed: {str(e)}",
                        provider=provider
                    )
        
        raise LLMError("Max retries exceeded", provider=provider)
    
    def _clean_json_response(self, content: str) -> str:
        """
        Clean LLM response to extract JSON.
        
        Handles cases where LLM wraps JSON in markdown code blocks.
        """
        content = content.strip()
        
        # Remove markdown code blocks
        if content.startswith("```json"):
            content = content[7:]
        elif content.startswith("```"):
            content = content[3:]
        
        if content.endswith("```"):
            content = content[:-3]
        
        return content.strip()
    
    @property
    def is_available(self) -> bool:
        """Check if at least one LLM is available."""
        return self._primary_llm is not None or self._fallback_llm is not None
