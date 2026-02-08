"""
TalentMatch Resume Agent
========================
Main agent orchestrating search, matching, and conversation.
"""

import logging
from typing import List, Optional, Dict, Any, Tuple

from talentmatch.config import settings
from talentmatch.core.models import SearchResult, MatchResult
from talentmatch.retrieval import RetrievalPipeline
from talentmatch.generation import MatchingChain, ResponseFormatter, PromptTemplates
from talentmatch.agents.session_manager import SessionManager, Session

logger = logging.getLogger(__name__)


class ResumeAgent:
    """
    Main agent for candidate search and evaluation.
    
    Handles:
        - Intent classification
        - Search queries
        - Follow-up questions
        - Session management
    
    Usage:
        agent = ResumeAgent()
        
        # Process a message
        response, matches = agent.process_message(
            message="Find senior Python developers",
            session_id="user_123"
        )
    """
    
    def __init__(
        self,
        retrieval_pipeline: Optional[RetrievalPipeline] = None,
        session_manager: Optional[SessionManager] = None,
    ):
        """
        Initialize the resume agent.
        
        Args:
            retrieval_pipeline: Pre-configured retrieval pipeline
            session_manager: Session manager instance
        """
        self.retrieval = retrieval_pipeline or RetrievalPipeline()
        self.sessions = session_manager or SessionManager()
        self.chain = MatchingChain()
        self.formatter = ResponseFormatter()
        self.prompts = PromptTemplates()
        
        logger.info("ResumeAgent initialized")
    
    def process_message(
        self,
        message: str,
        session_id: Optional[str] = None,
    ) -> Tuple[str, List[MatchResult]]:
        """
        Process a user message and return response.
        
        Args:
            message: User message
            session_id: Session ID for conversation continuity
            
        Returns:
            Tuple of (response_text, match_results)
        """
        # Get or create session
        session = self.sessions.get_or_create_session(session_id)
        
        # Add user message to history
        session.add_message("user", message)
        
        # Classify intent
        intent = self._classify_intent(message, session)
        logger.info(f"Classified intent: {intent}")
        
        # Route based on intent
        if intent == "SEARCH":
            response, matches = self._handle_search(message, session)
        elif intent == "FOLLOWUP":
            response, matches = self._handle_followup(message, session)
        else:
            response, matches = self._handle_general(message, session)
        
        # Add assistant response to history
        session.add_message("assistant", response)
        
        return response, matches
    
    def _classify_intent(
        self,
        message: str,
        session: Session,
    ) -> str:
        """Classify user intent."""
        # Simple heuristics first
        message_lower = message.lower()
        
        # Keywords suggesting new search
        search_keywords = [
            "find", "search", "look for", "candidates",
            "resumes", "shortlist", "hiring", "job description",
            "jd:", "looking for", "need someone"
        ]
        
        # If no previous context, assume search
        if not session.current_results:
            for keyword in search_keywords:
                if keyword in message_lower:
                    return "SEARCH"
            # Default to search for new sessions
            return "SEARCH"
        
        # Follow-up indicators
        followup_keywords = [
            "what about", "how about", "tell me more",
            "which one", "compare", "why", "explain",
            "the first", "the second", "candidate",
            "their", "they", "this one"
        ]
        
        for keyword in followup_keywords:
            if keyword in message_lower:
                return "FOLLOWUP"
        
        # Use LLM for ambiguous cases
        try:
            return self.chain.classify_intent(message)
        except Exception as e:
            logger.warning(f"Intent classification failed: {e}")
            return "SEARCH"  # Default to search
    
    def _handle_search(
        self,
        query: str,
        session: Session,
    ) -> Tuple[str, List[MatchResult]]:
        """Handle a search query."""
        logger.info(f"Processing search query: {query[:100]}...")
        
        # Perform retrieval
        try:
            results = self.retrieval.search(
                query=query,
                rerank_top_k=settings.rerank_top_k,
            )
        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            return f"Sorry, search failed: {e}", []
        
        if not results:
            return "No candidates found matching your criteria.", []
        
        # Generate structured matches
        try:
            matches = self.chain.match_structured(query, results)
        except Exception as e:
            logger.warning(f"Structured matching failed: {e}")
            # Fallback to basic results
            matches = [
                MatchResult(
                    resume_id=r.resume_id,
                    filename=r.filename,
                    jd_relevance=min(r.score, 1.0),
                    profile_summary=r.preview[:200] if r.preview else "",
                    key_skills=r.skills[:5],
                )
                for r in results
            ]
        
        # Update session context
        session.update_search_context(query, results, matches)
        
        # Format response
        response = self.formatter.match_results_to_markdown(matches)
        
        return response, matches
    
    def _handle_followup(
        self,
        question: str,
        session: Session,
    ) -> Tuple[str, List[MatchResult]]:
        """Handle a follow-up question."""
        logger.info(f"Processing follow-up: {question[:100]}...")
        
        if not session.current_results:
            return "I don't have any previous search context. Please start with a search query.", []
        
        # Get context and history
        context = session.context_summary
        history = session.get_history_text(max_messages=6)
        
        # Generate response
        try:
            response = self.chain.answer_followup(
                query=question,
                context=context,
                history=history,
            )
        except Exception as e:
            logger.error(f"Follow-up failed: {e}")
            return f"Sorry, I couldn't process that question: {e}", session.current_matches
        
        return response, session.current_matches
    
    def _handle_general(
        self,
        message: str,
        session: Session,
    ) -> Tuple[str, List[MatchResult]]:
        """Handle general questions."""
        # Treat as follow-up if context exists
        if session.current_results:
            return self._handle_followup(message, session)
        
        # Otherwise provide help
        help_text = """
I'm here to help you find the best candidates!

**What I can do:**
- 🔍 Search for candidates based on skills, roles, or job descriptions
- 📊 Rank and evaluate candidates against your requirements
- 💬 Answer follow-up questions about the results

**Try asking:**
- "Find Python developers with AWS experience"
- "Shortlist candidates for a Senior Financial Analyst role"
- "Who has the most experience in project management?"
        """.strip()
        
        return help_text, []
    
    def get_session(self, session_id: str) -> Optional[Session]:
        """Get a session by ID."""
        return self.sessions.get_session(session_id)
    
    def clear_session(self, session_id: str) -> bool:
        """Clear a session."""
        return self.sessions.delete_session(session_id)
