# TalentMatch - Intelligent Candidate Matching System

An AI-powered resume matching and evaluation system that uses semantic search, hybrid retrieval, and Generative AI to intelligently match candidates to job descriptions.

## Features

- **Semantic Search**: Goes beyond keyword matching to understand meaning
- **Hybrid Retrieval**: Combines dense embeddings + sparse TF-IDF for best results
- **Cross-Encoder Reranking**: Improves precision with neural reranking
- **LLM-Powered Parsing**: Extracts structured data from resumes
- **Explainable Matching**: Provides insights on strengths, gaps, and fit
- **Multi-Provider Support**: Gemini (primary) + Groq (fallback)

## Project Structure

```
talentmatch/
├── config/           # Configuration management
├── core/             # Data models and exceptions
├── ingestion/        # Document loading and parsing
├── vectorstore/      # Vector database abstraction
├── retrieval/        # Search and reranking
├── generation/       # LLM response generation (Phase 2)
├── api/              # FastAPI backend (Phase 2)
├── ui/               # Streamlit interface (Phase 2)
├── tests/            # Unit and integration tests
├── data/             # Resume and JD datasets
└── artifacts/        # Saved models and vectorizers
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment
```bash
cp .env.example .env
# Edit .env with your API keys
```

### 3. Run Ingestion
```python
from talentmatch.ingestion import IngestionPipeline

pipeline = IngestionPipeline()
pipeline.ingest_folder("data/resumes/")
```

### 4. Search Candidates
```python
from talentmatch.retrieval import RetrievalPipeline

retriever = RetrievalPipeline()
results = retriever.search("Senior Accountant with 5+ years experience")
```

## Configuration

All configuration is managed via environment variables. See `.env.example` for options.

## Testing

```bash
pytest tests/ -v
```

## License

MIT
