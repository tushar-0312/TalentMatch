"""
TalentMatch FastAPI Application
===============================
REST API for candidate search and matching.
"""

import logging
from typing import List, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, File, UploadFile, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from talentmatch.config import settings
from talentmatch.core.models import MatchResult
from talentmatch.agents import ResumeAgent

logger = logging.getLogger(__name__)

# =============================================================================
# Request/Response Models
# =============================================================================

class ChatRequest(BaseModel):
    """Chat message request."""
    message: str = Field(..., description="User message or query")
    session_id: Optional[str] = Field(None, description="Session ID for context")


class ChatResponse(BaseModel):
    """Chat response with matches."""
    response: str = Field(..., description="Assistant response")
    session_id: str = Field(..., description="Session ID")
    matches: List[dict] = Field(default_factory=list, description="Matching candidates")


class SearchRequest(BaseModel):
    """Direct search request."""
    query: str = Field(..., description="Search query or job description")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of results")


class SearchResponse(BaseModel):
    """Search results response."""
    query: str
    results: List[dict]
    count: int


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    vector_store: dict


class IngestRequest(BaseModel):
    """Ingestion request."""
    folder_path: str = Field(..., description="Path to folder with resumes")


class IngestResponse(BaseModel):
    """Ingestion response."""
    status: str
    count: int
    message: str


# =============================================================================
# Application Factory
# =============================================================================

# Global agent instance (initialized on startup)
_agent: Optional[ResumeAgent] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize agent on startup."""
    global _agent
    logger.info("Initializing TalentMatch API...")
    
    try:
        _agent = ResumeAgent()
        logger.info("ResumeAgent initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize agent: {e}")
        _agent = None
    
    yield
    
    # Cleanup
    logger.info("Shutting down TalentMatch API")


def create_app() -> FastAPI:
    """
    Create and configure FastAPI application.
    
    Returns:
        FastAPI: Configured application
    """
    app = FastAPI(
        title="TalentMatch API",
        description="Intelligent Candidate Matching System",
        version="1.0.0",
        lifespan=lifespan,
    )
    
    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    return app


# Create app instance
app = create_app()


# =============================================================================
# API Endpoints
# =============================================================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API health status."""
    if _agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    try:
        stats = _agent.retrieval.vector_store.get_stats()
        return HealthResponse(status="healthy", vector_store=stats)
    except Exception as e:
        return HealthResponse(status="degraded", vector_store={"error": str(e)})


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Process a chat message.
    
    Handles both new searches and follow-up questions.
    """
    if _agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    try:
        response, matches = _agent.process_message(
            message=request.message,
            session_id=request.session_id,
        )
        
        # Get session ID
        session = _agent.sessions.get_or_create_session(request.session_id)
        
        # Convert matches to dicts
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
        
        return ChatResponse(
            response=response,
            session_id=session.session_id,
            matches=matches_dict,
        )
        
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """
    Direct search endpoint (no conversation context).
    """
    if _agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    try:
        results = _agent.retrieval.search(
            query=request.query,
            rerank_top_k=request.top_k,
        )
        
        results_dict = [
            {
                "resume_id": r.resume_id,
                "filename": r.filename,
                "score": r.score,
                "rerank_score": r.rerank_score,
                "skills": r.skills,
                "roles": r.roles,
                "preview": r.preview,
            }
            for r in results
        ]
        
        return SearchResponse(
            query=request.query,
            results=results_dict,
            count=len(results_dict),
        )
        
    except Exception as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest", response_model=IngestResponse)
async def ingest_folder(request: IngestRequest):
    """
    Ingest resumes from a folder.
    
    Note: This is a long-running operation.
    """
    if _agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    try:
        from talentmatch.ingestion import IngestionPipeline
        from talentmatch.vectorstore import EmbeddingManager
        
        # Create ingestion pipeline
        pipeline = IngestionPipeline()
        embedding_manager = EmbeddingManager()
        
        # Ingest folder
        documents = pipeline.ingest_folder(request.folder_path)
        
        if not documents:
            return IngestResponse(
                status="warning",
                count=0,
                message="No documents found in folder",
            )
        
        # Encode and upsert
        documents = embedding_manager.encode_documents(documents, fit_tfidf=True)
        count = _agent.retrieval.vector_store.upsert(documents)
        
        return IngestResponse(
            status="success",
            count=count,
            message=f"Successfully ingested {count} resumes",
        )
        
    except Exception as e:
        logger.error(f"Ingestion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    """Delete a chat session."""
    if _agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    deleted = _agent.clear_session(session_id)
    
    if deleted:
        return {"status": "deleted", "session_id": session_id}
    else:
        raise HTTPException(status_code=404, detail="Session not found")


@app.get("/stats")
async def get_stats():
    """Get system statistics."""
    if _agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    try:
        return {
            "vector_store": _agent.retrieval.vector_store.get_stats(),
            "active_sessions": len(_agent.sessions.list_sessions()),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# Run Server
# =============================================================================

def run_server(host: str = "0.0.0.0", port: int = 8000):
    """Run the FastAPI server."""
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
