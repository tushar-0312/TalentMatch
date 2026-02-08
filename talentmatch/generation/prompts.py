"""
TalentMatch Prompt Templates
============================
Centralized prompt templates for LLM interactions.
"""

from typing import Dict, Any


class PromptTemplates:
    """
    Collection of prompt templates for various LLM tasks.
    
    Usage:
        prompts = PromptTemplates()
        prompt = prompts.get_matching_prompt(query, sources)
    """
    
    # =========================================================================
    # Resume Matching Prompt
    # =========================================================================
    MATCHING_TEMPLATE = """
You are an AI assistant helping with resume search and candidate shortlisting.

You will be given:
- A user question or Job Description (JD)
- Context made of numbered resume snippets like [0], [1], [2], etc.

USE ONLY THIS CONTEXT FOR ANSWERING.

When you mention a candidate, reference the snippets with their IDs like [0], [1], etc.

If the question is JD-based or a shortlisting request, provide a ranked list of the most relevant candidates with:
1. Candidate ID and name (if available)
2. Relevance score (High/Medium/Low)
3. Key matching skills
4. A brief explanation of fit (2-3 sentences)
5. Any potential gaps or concerns

Context:
{sources}

Question/JD:
{query}

Answer:
""".strip()

    # =========================================================================
    # Structured Output Prompt (JSON)
    # =========================================================================
    STRUCTURED_MATCHING_TEMPLATE = """
You are an AI assistant that evaluates candidate-job fit and returns structured JSON.

Analyze the candidates against the job requirements and return a JSON array.
Return ONLY valid JSON, no markdown or commentary.

Schema for each candidate:
{{
  "resume_id": "string",
  "filename": "string or null",
  "link": "string or null",
  "jd_relevance": number (0.0 to 1.0),
  "profile_summary": "2-4 line summary of candidate fit",
  "key_skills": ["matching skills"],
  "risks_or_flags": ["potential concerns or gaps"]
}}

Context (Resume Snippets):
{sources}

Job Description/Query:
{query}

Return a JSON array of candidate evaluations, ordered by relevance (highest first):
""".strip()

    # =========================================================================
    # QA Follow-up Prompt
    # =========================================================================
    QA_TEMPLATE = """
You are an AI assistant helping with follow-up questions about candidates.

Previous context and shortlist:
{context}

Conversation history:
{history}

Current question:
{query}

Provide a helpful, concise answer based on the available information.
If referring to specific candidates, use their IDs or names.

Answer:
""".strip()

    # =========================================================================
    # Intent Classification Prompt
    # =========================================================================
    INTENT_TEMPLATE = """
Classify the user's intent into one of these categories:

1. SEARCH - User wants to search/shortlist candidates (new query, JD, or search request)
2. FOLLOWUP - User is asking a follow-up question about previous results
3. GENERAL - General question not related to candidate search

User message:
{message}

Return ONLY one word: SEARCH, FOLLOWUP, or GENERAL
""".strip()

    # =========================================================================
    # Context Building Template
    # =========================================================================
    CONTEXT_SNIPPET_TEMPLATE = """
[{index}] Resume ID: {resume_id}
File: {filename}
Roles: {roles}
Skills: {skills}
Preview: {preview}
""".strip()

    def __init__(self):
        """Initialize prompt templates."""
        pass
    
    def get_matching_prompt(
        self,
        query: str,
        sources: str,
    ) -> str:
        """
        Get the resume matching prompt.
        
        Args:
            query: User query or job description
            sources: Formatted context snippets
            
        Returns:
            str: Formatted prompt
        """
        return self.MATCHING_TEMPLATE.format(
            query=query,
            sources=sources,
        )
    
    def get_structured_matching_prompt(
        self,
        query: str,
        sources: str,
    ) -> str:
        """
        Get structured (JSON) matching prompt.
        
        Args:
            query: User query or job description
            sources: Formatted context snippets
            
        Returns:
            str: Formatted prompt
        """
        return self.STRUCTURED_MATCHING_TEMPLATE.format(
            query=query,
            sources=sources,
        )
    
    def get_qa_prompt(
        self,
        query: str,
        context: str,
        history: str = "",
    ) -> str:
        """
        Get QA follow-up prompt.
        
        Args:
            query: Current question
            context: Previous search context
            history: Conversation history
            
        Returns:
            str: Formatted prompt
        """
        return self.QA_TEMPLATE.format(
            query=query,
            context=context,
            history=history or "No previous conversation.",
        )
    
    def get_intent_prompt(self, message: str) -> str:
        """
        Get intent classification prompt.
        
        Args:
            message: User message to classify
            
        Returns:
            str: Formatted prompt
        """
        return self.INTENT_TEMPLATE.format(message=message)
    
    def format_context_snippets(
        self,
        results: list,
    ) -> str:
        """
        Format search results into context snippets.
        
        Args:
            results: List of SearchResult objects
            
        Returns:
            str: Formatted context string
        """
        snippets = []
        
        for i, result in enumerate(results):
            snippet = self.CONTEXT_SNIPPET_TEMPLATE.format(
                index=i,
                resume_id=result.resume_id,
                filename=result.filename or "N/A",
                roles=", ".join(result.roles[:5]) or "N/A",
                skills=", ".join(result.skills[:10]) or "N/A",
                preview=result.preview[:400] if result.preview else "N/A",
            )
            snippets.append(snippet)
        
        return "\n\n".join(snippets)
