"""
TalentMatch LLM Chains
======================
LangChain chains for candidate matching and QA.
"""

import json
import logging
from typing import List, Optional, Dict, Any

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableLambda

from talentmatch.config import settings
from talentmatch.core.models import SearchResult, MatchResult
from talentmatch.core.exceptions import LLMError
from talentmatch.generation.prompts import PromptTemplates

logger = logging.getLogger(__name__)


class MatchingChain:
    """
    LLM chain for candidate matching and evaluation.
    
    Provides both text and structured (JSON) output modes.
    
    Usage:
        chain = MatchingChain()
        
        # Text response
        response = chain.match(query, results)
        
        # Structured response
        matches = chain.match_structured(query, results)
    """
    
    def __init__(
        self,
        use_fallback: bool = True,
    ):
        """
        Initialize matching chain.
        
        Args:
            use_fallback: Whether to use Groq as fallback
        """
        self.use_fallback = use_fallback
        self.prompts = PromptTemplates()
        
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
                    temperature=settings.llm_temperature,
                )
                logger.info(f"Initialized Gemini: {settings.llm_model}")
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini: {e}")
        
        if self.use_fallback and settings.groq_api_key:
            try:
                self._fallback_llm = ChatGroq(
                    model=settings.fallback_llm_model,
                    api_key=settings.groq_api_key,
                    temperature=settings.llm_temperature,
                )
                logger.info(f"Initialized Groq: {settings.fallback_llm_model}")
            except Exception as e:
                logger.warning(f"Failed to initialize Groq: {e}")
    
    def match(
        self,
        query: str,
        results: List[SearchResult],
    ) -> str:
        """
        Generate text-based matching response.
        
        Args:
            query: Job description or search query
            results: Search results to evaluate
            
        Returns:
            str: LLM-generated matching analysis
        """
        if not results:
            return "No candidates found matching your query."
        
        # Format context
        sources = self.prompts.format_context_snippets(results)
        prompt = self.prompts.get_matching_prompt(query, sources)
        
        # Call LLM
        response = self._call_llm(prompt)
        return response
    
    def match_structured(
        self,
        query: str,
        results: List[SearchResult],
    ) -> List[MatchResult]:
        """
        Generate structured matching response as MatchResult objects.
        
        Args:
            query: Job description or search query
            results: Search results to evaluate
            
        Returns:
            List[MatchResult]: Structured match evaluations
        """
        if not results:
            return []
        
        # Format context
        sources = self.prompts.format_context_snippets(results)
        prompt = self.prompts.get_structured_matching_prompt(query, sources)
        
        # Call LLM
        response = self._call_llm(prompt)
        
        # Parse JSON response
        try:
            data = self._parse_json_response(response)
            
            matches = []
            for item in data:
                match = MatchResult(
                    resume_id=item.get("resume_id", "unknown"),
                    filename=item.get("filename"),
                    link=item.get("link"),
                    jd_relevance=float(item.get("jd_relevance", 0.5)),
                    profile_summary=item.get("profile_summary", ""),
                    key_skills=item.get("key_skills", []),
                    risks_or_flags=item.get("risks_or_flags", []),
                )
                matches.append(match)
            
            return matches
            
        except Exception as e:
            logger.warning(f"Failed to parse structured response: {e}")
            # Return basic matches from results
            return [
                MatchResult(
                    resume_id=r.resume_id,
                    filename=r.filename,
                    jd_relevance=min(r.score, 1.0),
                    profile_summary=r.preview[:200] if r.preview else "",
                    key_skills=r.skills[:5],
                )
                for r in results
            ]
    
    def answer_followup(
        self,
        query: str,
        context: str,
        history: str = "",
    ) -> str:
        """
        Answer a follow-up question about previous results.
        
        Args:
            query: Follow-up question
            context: Previous search context
            history: Conversation history
            
        Returns:
            str: Answer to the question
        """
        prompt = self.prompts.get_qa_prompt(query, context, history)
        return self._call_llm(prompt)
    
    def classify_intent(self, message: str) -> str:
        """
        Classify user message intent.
        
        Args:
            message: User message
            
        Returns:
            str: Intent classification (SEARCH, FOLLOWUP, or GENERAL)
        """
        prompt = self.prompts.get_intent_prompt(message)
        response = self._call_llm(prompt)
        
        # Extract intent
        response = response.strip().upper()
        
        if "SEARCH" in response:
            return "SEARCH"
        elif "FOLLOWUP" in response:
            return "FOLLOWUP"
        else:
            return "GENERAL"
    
    def _call_llm(self, prompt: str) -> str:
        """Call LLM with fallback logic."""
        
        # Try primary
        if self._primary_llm:
            try:
                response = self._primary_llm.invoke(prompt)
                return getattr(response, "content", str(response))
            except Exception as e:
                logger.warning(f"Primary LLM failed: {e}")
                if not self._fallback_llm:
                    raise LLMError(f"LLM call failed: {e}", provider="gemini")
        
        # Try fallback
        if self._fallback_llm:
            try:
                response = self._fallback_llm.invoke(prompt)
                return getattr(response, "content", str(response))
            except Exception as e:
                raise LLMError(f"LLM call failed: {e}", provider="groq")
        
        raise LLMError("No LLM available")
    
    def _parse_json_response(self, response: str) -> list:
        """Parse JSON from LLM response."""
        # Clean up response
        content = response.strip()
        
        # Remove markdown code blocks
        if content.startswith("```json"):
            content = content[7:]
        elif content.startswith("```"):
            content = content[3:]
        
        if content.endswith("```"):
            content = content[:-3]
        
        content = content.strip()
        
        # Parse JSON
        return json.loads(content)
    
    @property
    def is_available(self) -> bool:
        """Check if at least one LLM is available."""
        return self._primary_llm is not None or self._fallback_llm is not None
