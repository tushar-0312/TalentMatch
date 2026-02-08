"""
TalentMatch Response Formatter
==============================
Format LLM responses for different output contexts.
"""

import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

from talentmatch.config import settings
from talentmatch.core.models import SearchResult, MatchResult

logger = logging.getLogger(__name__)


class ResponseFormatter:
    """
    Format search and match results for different contexts.
    
    Supports formatting for:
        - API responses (JSON)
        - Streamlit UI (Markdown/HTML)
        - Console output (Plain text)
    
    Usage:
        formatter = ResponseFormatter()
        
        # For Streamlit
        markdown = formatter.to_markdown(results)
        
        # For API
        json_data = formatter.to_dict(matches)
    """
    
    def __init__(
        self,
        resume_base_path: Optional[str] = None,
    ):
        """
        Initialize formatter.
        
        Args:
            resume_base_path: Base path for resume file links
        """
        self.resume_base_path = resume_base_path or settings.resume_dir
    
    # =========================================================================
    # Search Results Formatting
    # =========================================================================
    
    def search_results_to_markdown(
        self,
        results: List[SearchResult],
        show_scores: bool = True,
    ) -> str:
        """
        Format search results as Markdown for Streamlit.
        
        Args:
            results: Search results to format
            show_scores: Whether to show relevance scores
            
        Returns:
            str: Markdown formatted string
        """
        if not results:
            return "No candidates found matching your query."
        
        lines = [f"### Found {len(results)} matching candidates\n"]
        
        for i, result in enumerate(results, 1):
            # Header with resume ID
            lines.append(f"**{i}. {result.resume_id}**")
            
            # Scores
            if show_scores:
                score_text = f"Relevance: {result.score:.2f}"
                if result.rerank_score is not None:
                    score_text += f" | Rerank: {result.rerank_score:.2f}"
                lines.append(f"📊 {score_text}")
            
            # Skills
            if result.skills:
                skills_str = ", ".join(result.skills[:8])
                lines.append(f"🛠️ **Skills:** {skills_str}")
            
            # Roles
            if result.roles:
                roles_str = ", ".join(result.roles[:3])
                lines.append(f"💼 **Roles:** {roles_str}")
            
            # File link
            if result.filename:
                file_path = Path(self.resume_base_path) / result.filename
                lines.append(f"📄 File: `{result.filename}`")
            
            lines.append("---")
        
        return "\n".join(lines)
    
    def search_results_to_dict(
        self,
        results: List[SearchResult],
    ) -> List[Dict[str, Any]]:
        """
        Format search results as list of dicts for API.
        
        Args:
            results: Search results
            
        Returns:
            List[Dict]: JSON-serializable list
        """
        return [
            {
                "resume_id": r.resume_id,
                "filename": r.filename,
                "score": round(r.score, 4),
                "rerank_score": round(r.rerank_score, 4) if r.rerank_score else None,
                "skills": r.skills,
                "roles": r.roles,
                "companies": r.companies,
                "preview": r.preview,
            }
            for r in results
        ]
    
    # =========================================================================
    # Match Results Formatting
    # =========================================================================
    
    def match_results_to_markdown(
        self,
        matches: List[MatchResult],
    ) -> str:
        """
        Format match results as Markdown for Streamlit.
        
        Args:
            matches: Match results with LLM analysis
            
        Returns:
            str: Markdown formatted string
        """
        if not matches:
            return "No matching candidates found."
        
        lines = [f"### 🎯 Top {len(matches)} Candidate Matches\n"]
        
        for i, match in enumerate(matches, 1):
            # Relevance indicator
            if match.jd_relevance >= 0.8:
                relevance_emoji = "🟢"
                relevance_label = "High"
            elif match.jd_relevance >= 0.5:
                relevance_emoji = "🟡"
                relevance_label = "Medium"
            else:
                relevance_emoji = "🔴"
                relevance_label = "Low"
            
            lines.append(f"#### {i}. {match.resume_id}")
            lines.append(
                f"{relevance_emoji} **Relevance:** {relevance_label} "
                f"({match.jd_relevance:.0%})"
            )
            
            # Summary
            if match.profile_summary:
                lines.append(f"\n{match.profile_summary}")
            
            # Key skills
            if match.key_skills:
                skills_str = ", ".join(match.key_skills[:8])
                lines.append(f"\n✅ **Key Skills:** {skills_str}")
            
            # Risks
            if match.risks_or_flags:
                risks_str = ", ".join(match.risks_or_flags[:3])
                lines.append(f"\n⚠️ **Considerations:** {risks_str}")
            
            # File link
            if match.filename:
                lines.append(f"\n📄 `{match.filename}`")
            
            lines.append("\n---")
        
        return "\n".join(lines)
    
    def match_results_to_dict(
        self,
        matches: List[MatchResult],
    ) -> List[Dict[str, Any]]:
        """
        Format match results as list of dicts for API.
        
        Args:
            matches: Match results
            
        Returns:
            List[Dict]: JSON-serializable list
        """
        return [
            {
                "resume_id": m.resume_id,
                "filename": m.filename,
                "link": m.link,
                "jd_relevance": round(m.jd_relevance, 4),
                "profile_summary": m.profile_summary,
                "key_skills": m.key_skills,
                "risks_or_flags": m.risks_or_flags,
            }
            for m in matches
        ]
    
    # =========================================================================
    # Shortlist Formatting (for Streamlit sidebar)
    # =========================================================================
    
    def format_shortlist(
        self,
        matches: List[MatchResult],
        max_items: int = 5,
    ) -> str:
        """
        Format a compact shortlist for Streamlit sidebar.
        
        Args:
            matches: Match results
            max_items: Maximum items to show
            
        Returns:
            str: Compact markdown
        """
        if not matches:
            return "*No candidates shortlisted yet*"
        
        lines = []
        for i, match in enumerate(matches[:max_items], 1):
            relevance_pct = f"{match.jd_relevance:.0%}"
            lines.append(f"{i}. **{match.resume_id}** ({relevance_pct})")
        
        if len(matches) > max_items:
            lines.append(f"*...and {len(matches) - max_items} more*")
        
        return "\n".join(lines)
    
    # =========================================================================
    # Console Output
    # =========================================================================
    
    def to_console(
        self,
        results: List[SearchResult],
    ) -> str:
        """
        Format results for console output.
        
        Args:
            results: Search results
            
        Returns:
            str: Plain text formatted
        """
        if not results:
            return "No results found."
        
        lines = [f"Found {len(results)} candidates:\n"]
        
        for i, r in enumerate(results, 1):
            lines.append(f"{i}. {r.resume_id}")
            lines.append(f"   Score: {r.score:.3f}")
            if r.skills:
                lines.append(f"   Skills: {', '.join(r.skills[:5])}")
            lines.append("")
        
        return "\n".join(lines)
