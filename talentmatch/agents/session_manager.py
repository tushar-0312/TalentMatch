"""
TalentMatch Session Manager
===========================
Manages conversation state and history.
"""

import logging
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
from datetime import datetime
import uuid

from talentmatch.core.models import SearchResult, MatchResult

logger = logging.getLogger(__name__)


@dataclass
class Message:
    """Single conversation message."""
    role: str  # "user" or "assistant"
    content: str
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class Session:
    """User session with conversation history and search context."""
    session_id: str
    created_at: datetime = field(default_factory=datetime.now)
    messages: List[Message] = field(default_factory=list)
    
    # Current search context
    current_query: Optional[str] = None
    current_results: List[SearchResult] = field(default_factory=list)
    current_matches: List[MatchResult] = field(default_factory=list)
    
    # Context string for follow-up questions
    context_summary: str = ""
    
    def add_message(self, role: str, content: str) -> None:
        """Add a message to history."""
        self.messages.append(Message(role=role, content=content))
    
    def get_history_text(self, max_messages: int = 10) -> str:
        """Get conversation history as text."""
        recent = self.messages[-max_messages:]
        lines = []
        for msg in recent:
            lines.append(f"{msg.role.upper()}: {msg.content}")
        return "\n".join(lines)
    
    def update_search_context(
        self,
        query: str,
        results: List[SearchResult],
        matches: Optional[List[MatchResult]] = None,
    ) -> None:
        """Update the current search context."""
        self.current_query = query
        self.current_results = results
        if matches:
            self.current_matches = matches
        
        # Build context summary
        summaries = []
        for i, r in enumerate(results[:5]):
            summaries.append(f"[{i}] {r.resume_id}: {', '.join(r.skills[:5])}")
        self.context_summary = "\n".join(summaries)
    
    def clear_context(self) -> None:
        """Clear search context but keep history."""
        self.current_query = None
        self.current_results = []
        self.current_matches = []
        self.context_summary = ""


class SessionManager:
    """
    Manages multiple user sessions.
    
    Thread-safe session storage for multi-user scenarios.
    
    Usage:
        manager = SessionManager()
        session = manager.get_or_create_session("user_123")
        session.add_message("user", "Find Python developers")
    """
    
    def __init__(self):
        """Initialize session manager."""
        self._sessions: Dict[str, Session] = {}
    
    def get_or_create_session(
        self,
        session_id: Optional[str] = None,
    ) -> Session:
        """
        Get existing session or create new one.
        
        Args:
            session_id: Session ID (generates new if None)
            
        Returns:
            Session: User session
        """
        if session_id is None:
            session_id = str(uuid.uuid4())
        
        if session_id not in self._sessions:
            self._sessions[session_id] = Session(session_id=session_id)
            logger.info(f"Created new session: {session_id}")
        
        return self._sessions[session_id]
    
    def get_session(self, session_id: str) -> Optional[Session]:
        """
        Get session by ID.
        
        Args:
            session_id: Session ID
            
        Returns:
            Session or None if not found
        """
        return self._sessions.get(session_id)
    
    def delete_session(self, session_id: str) -> bool:
        """
        Delete a session.
        
        Args:
            session_id: Session ID
            
        Returns:
            bool: True if deleted
        """
        if session_id in self._sessions:
            del self._sessions[session_id]
            logger.info(f"Deleted session: {session_id}")
            return True
        return False
    
    def list_sessions(self) -> List[str]:
        """Get list of active session IDs."""
        return list(self._sessions.keys())
    
    def cleanup_old_sessions(
        self,
        max_age_hours: int = 24,
    ) -> int:
        """
        Clean up old sessions.
        
        Args:
            max_age_hours: Maximum session age in hours
            
        Returns:
            int: Number of sessions cleaned up
        """
        now = datetime.now()
        to_delete = []
        
        for session_id, session in self._sessions.items():
            age = now - session.created_at
            if age.total_seconds() > max_age_hours * 3600:
                to_delete.append(session_id)
        
        for session_id in to_delete:
            del self._sessions[session_id]
        
        if to_delete:
            logger.info(f"Cleaned up {len(to_delete)} old sessions")
        
        return len(to_delete)
