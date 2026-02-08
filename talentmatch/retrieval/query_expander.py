"""
TalentMatch Query Expander
==========================
Multi-query expansion using LLM to improve recall.
"""

import logging
from typing import List, Optional

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from talentmatch.config import settings
from talentmatch.core.models import SearchQuery
from talentmatch.core.exceptions import LLMError

logger = logging.getLogger(__name__)


QUERY_EXPANSION_PROMPT = """
You are helping improve a resume search query using Multi-Query Expansion.
The user may provide a simple query or a full Job Description (JD).

Generate 3 different variations of the query, each focusing on different important aspects:
1. Focus on technical skills and technologies
2. Focus on job roles and responsibilities
3. Focus on industry experience and domain knowledge

Return ONLY the 3 variations, one per line. No numbering, no explanations.

Query/JD:
{query}
""".strip()


class QueryExpander:
    """
    Expand queries using LLM for better recall.
    
    Multi-query expansion generates variations of the original query
    to capture different aspects and improve retrieval coverage.
    
    Usage:
        expander = QueryExpander()
        search_query = expander.expand("senior financial analyst")
        print(search_query.expanded_queries)
    """
    
    def __init__(
        self,
        use_fallback: bool = True,
        num_variations: int = 3,
    ):
        """
        Initialize the query expander.
        
        Args:
            use_fallback: Whether to use Groq as fallback
            num_variations: Number of query variations to generate
        """
        self.use_fallback = use_fallback
        self.num_variations = num_variations
        
        self._primary_llm = None
        self._fallback_llm = None
        
        self._init_llms()
    
    def _init_llms(self) -> None:
        """Initialize LLM clients."""
        if settings.google_api_key:
            try:
                self._primary_llm = ChatGoogleGenerativeAI(
                    model=settings.llm_model,
                    api_key=settings.google_api_key,
                    temperature=0.3,  # Slightly creative for variations
                )
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini: {e}")
        
        if self.use_fallback and settings.groq_api_key:
            try:
                self._fallback_llm = ChatGroq(
                    model=settings.fallback_llm_model,
                    api_key=settings.groq_api_key,
                    temperature=0.3,
                )
            except Exception as e:
                logger.warning(f"Failed to initialize Groq: {e}")
    
    def expand(
        self,
        query: str,
        skip_on_error: bool = True,
    ) -> SearchQuery:
        """
        Expand a query into multiple variations.
        
        Args:
            query: Original query or job description
            skip_on_error: Return original query on LLM error
            
        Returns:
            SearchQuery: Query with expansions
        """
        if not query or not query.strip():
            return SearchQuery(original_query=query)
        
        # Try to expand with LLM
        expansions = []
        
        try:
            expansions = self._generate_expansions(query)
            logger.info(f"Generated {len(expansions)} query expansions")
        except LLMError as e:
            logger.warning(f"Query expansion failed: {e}")
            if not skip_on_error:
                raise
        
        return SearchQuery(
            original_query=query,
            expanded_queries=expansions,
        )
    
    def _generate_expansions(self, query: str) -> List[str]:
        """Generate query expansions using LLM."""
        prompt = QUERY_EXPANSION_PROMPT.format(query=query[:3000])
        
        # Try primary LLM
        if self._primary_llm:
            try:
                response = self._primary_llm.invoke(prompt)
                return self._parse_expansions(response)
            except Exception as e:
                logger.warning(f"Primary LLM expansion failed: {e}")
                if not self._fallback_llm:
                    raise LLMError("Query expansion failed", provider="gemini")
        
        # Try fallback LLM
        if self._fallback_llm:
            try:
                response = self._fallback_llm.invoke(prompt)
                return self._parse_expansions(response)
            except Exception as e:
                raise LLMError("Query expansion failed", provider="groq")
        
        raise LLMError("No LLM available for query expansion")
    
    def _parse_expansions(self, response) -> List[str]:
        """Parse LLM response into list of expansions."""
        content = getattr(response, "content", str(response))
        
        # Split by newlines and clean
        lines = content.strip().split("\n")
        expansions = []
        
        for line in lines:
            # Remove numbering like "1.", "- ", etc.
            clean = line.strip()
            if clean.startswith(("1.", "2.", "3.", "-", "*", "•")):
                clean = clean[2:].strip()
            if clean:
                expansions.append(clean)
        
        return expansions[:self.num_variations]
    
    @property
    def is_available(self) -> bool:
        """Check if at least one LLM is available."""
        return self._primary_llm is not None or self._fallback_llm is not None
