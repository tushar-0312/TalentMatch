"""
TalentMatch Streamlit UI
========================
Interactive chat interface for candidate matching.

Run with: streamlit run talentmatch/ui/streamlit_app.py
"""

import os
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import streamlit as st
from typing import List, Optional
import requests

from talentmatch.config import settings


# =============================================================================
# Page Configuration
# =============================================================================

st.set_page_config(
    page_title="TalentMatch - Candidate Search",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# Custom CSS
# =============================================================================

st.markdown("""
<style>
    /* Main container */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Chat messages */
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
    }
    
    /* Sidebar styling */
    .sidebar .sidebar-content {
        background-color: #f8f9fa;
    }
    
    /* Shortlist card */
    .shortlist-card {
        background-color: #f1f3f4;
        padding: 0.75rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
        border-left: 3px solid #4285f4;
    }
    
    /* Success badge */
    .success-badge {
        background-color: #34a853;
        color: white;
        padding: 0.2rem 0.5rem;
        border-radius: 0.25rem;
        font-size: 0.8rem;
    }
    
    /* Warning badge */
    .warning-badge {
        background-color: #fbbc04;
        color: black;
        padding: 0.2rem 0.5rem;
        border-radius: 0.25rem;
        font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# Session State Initialization
# =============================================================================

def init_session_state():
    """Initialize session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "shortlist" not in st.session_state:
        st.session_state.shortlist = []
    
    if "session_id" not in st.session_state:
        import uuid
        st.session_state.session_id = str(uuid.uuid4())
    
    if "agent" not in st.session_state:
        st.session_state.agent = None
    
    if "api_mode" not in st.session_state:
        st.session_state.api_mode = False  # Direct mode by default


# =============================================================================
# Agent Initialization
# =============================================================================

def get_agent():
    """Initialize the ResumeAgent (no caching to allow retries)."""
    try:
        from talentmatch.agents import ResumeAgent
        agent = ResumeAgent()
        return agent
    except Exception as e:
        import traceback
        error_msg = f"Failed to initialize agent: {e}\n{traceback.format_exc()}"
        st.error(error_msg)
        return None


# =============================================================================
# API Client (for API mode)
# =============================================================================

def call_api(endpoint: str, data: dict, method: str = "POST") -> dict:
    """Call the FastAPI backend."""
    api_url = st.session_state.get("api_url", "http://localhost:8000")
    url = f"{api_url}/{endpoint}"
    
    try:
        if method == "POST":
            response = requests.post(url, json=data, timeout=60)
        else:
            response = requests.get(url, params=data, timeout=30)
        
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {"error": str(e)}


# =============================================================================
# Message Processing
# =============================================================================

def get_direct_pipeline():
    """Get a direct retrieval pipeline (fallback when agent fails)."""
    try:
        from talentmatch.retrieval import RetrievalPipeline
        return RetrievalPipeline(use_query_expansion=False, use_reranking=True)
    except Exception as e:
        import traceback
        st.error(f"Failed to initialize pipeline: {e}\n{traceback.format_exc()}")
        return None

def process_message(user_message: str) -> tuple:
    """Process a user message and return response."""
    
    if st.session_state.api_mode:
        # Use API
        result = call_api("chat", {
            "message": user_message,
            "session_id": st.session_state.session_id,
        })
        
        if "error" in result:
            return f"Error: {result['error']}", []
        
        return result.get("response", ""), result.get("matches", [])
    
    else:
        # Try agent first
        agent = get_agent()
        if agent is not None:
            try:
                response, matches = agent.process_message(
                    message=user_message,
                    session_id=st.session_state.session_id,
                )
                
                # Convert matches to dicts for consistency
                matches_dict = [
                    {
                        "resume_id": m.resume_id,
                        "filename": m.filename,
                        "jd_relevance": m.jd_relevance,
                        "profile_summary": m.profile_summary,
                        "key_skills": m.key_skills,
                        "risks_or_flags": m.risks_or_flags,
                    }
                    for m in matches
                ]
                
                return response, matches_dict
                
            except Exception as e:
                st.warning(f"Agent error: {e}, falling back to direct search")
        
        # Fallback to direct search
        pipeline = get_direct_pipeline()
        if pipeline is None:
            return "Could not initialize search. Please check your configuration.", []
        
        try:
            results = pipeline.search(query=user_message, rerank_top_k=5)
            
            if not results:
                return "No matching candidates found.", []
            
            # Format response
            matches_dict = []
            response_lines = [f"Found **{len(results)}** matching candidates:\n"]
            
            for i, r in enumerate(results, 1):
                matches_dict.append({
                    "resume_id": r.resume_id,
                    "filename": r.filename,
                    "jd_relevance": min(r.score, 1.0),
                    "profile_summary": r.preview[:200] if r.preview else "",
                    "key_skills": r.skills[:5] if r.skills else [],
                    "risks_or_flags": [],
                })
                
                score_pct = min(r.score * 100, 100)
                skills_str = ", ".join(r.skills[:3]) if r.skills else "N/A"
                response_lines.append(f"**{i}. {r.filename}** ({score_pct:.0f}%)")
                response_lines.append(f"   Skills: {skills_str}\n")
            
            return "\n".join(response_lines), matches_dict
            
        except Exception as e:
            return f"Search error: {e}", []


# =============================================================================
# UI Components
# =============================================================================

def render_sidebar():
    """Render the sidebar with shortlist and settings."""
    with st.sidebar:
        st.title("🎯 TalentMatch")
        st.caption("Intelligent Candidate Matching")
        
        st.divider()
        
        # Shortlist section
        st.subheader("📋 Current Shortlist")
        
        if st.session_state.shortlist:
            for i, match in enumerate(st.session_state.shortlist[:5], 1):
                relevance = match.get("jd_relevance", 0)
                
                # Relevance color
                if relevance >= 0.8:
                    color = "🟢"
                elif relevance >= 0.5:
                    color = "🟡"
                else:
                    color = "🔴"
                
                st.markdown(f"""
                **{i}. {match.get('resume_id', 'Unknown')}** {color}  
                Relevance: {relevance:.0%}
                """)
            
            if len(st.session_state.shortlist) > 5:
                st.caption(f"...and {len(st.session_state.shortlist) - 5} more")
        else:
            st.info("No candidates shortlisted yet. Start a search!")
        
        st.divider()
        
        # Settings section
        with st.expander("⚙️ Settings"):
            st.session_state.api_mode = st.toggle(
                "Use API Mode",
                value=st.session_state.api_mode,
                help="Connect to FastAPI backend instead of direct mode"
            )
            
            if st.session_state.api_mode:
                st.session_state.api_url = st.text_input(
                    "API URL",
                    value="http://localhost:8000",
                )
            
            if st.button("🗑️ Clear Chat"):
                st.session_state.messages = []
                st.session_state.shortlist = []
                st.rerun()
        
        st.divider()
        
        # Quick actions
        st.subheader("🚀 Quick Actions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("💼 Sample JD", use_container_width=True):
                sample_jd = "Find candidates for a Senior Financial Analyst role with 5+ years experience in budget management and financial reporting"
                st.session_state.quick_message = sample_jd
        
        with col2:
            if st.button("🔍 Python Dev", use_container_width=True):
                sample_query = "Search for Python developers with AWS and Django experience"
                st.session_state.quick_message = sample_query


def render_chat():
    """Render the main chat interface."""
    st.title("💬 Candidate Search Assistant")
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Check for quick message
    quick_message = st.session_state.pop("quick_message", None)
    
    # Chat input
    placeholder = "Search for candidates or ask a question..."
    user_input = st.chat_input(placeholder) or quick_message
    
    if user_input:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": user_input})
        
        with st.chat_message("user"):
            st.markdown(user_input)
        
        # Process and get response
        with st.chat_message("assistant"):
            with st.spinner("Searching candidates..."):
                response, matches = process_message(user_input)
                st.markdown(response)
        
        # Add assistant message
        st.session_state.messages.append({"role": "assistant", "content": response})
        
        # Update shortlist if we have matches
        if matches:
            st.session_state.shortlist = matches
        
        st.rerun()


def render_welcome():
    """Render welcome message for new sessions."""
    if not st.session_state.messages:
        st.markdown("""
        ### 👋 Welcome to TalentMatch!
        
        I can help you find the best candidates for your roles.
        
        **Try asking:**
        - 🔍 "Find Python developers with AWS experience"
        - 📋 "Shortlist candidates for a Senior Financial Analyst position"
        - 💼 Paste a job description to find matching candidates
        
        ---
        """)


# =============================================================================
# Main Application
# =============================================================================

def main():
    """Main application entry point."""
    init_session_state()
    
    render_sidebar()
    render_welcome()
    render_chat()


if __name__ == "__main__":
    main()
