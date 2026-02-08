"""
TalentMatch Demo - Ingest Resumes and Search
"""
import sys
sys.path.insert(0, '.')

from talentmatch.config import settings
from talentmatch.ingestion import IngestionPipeline
from talentmatch.vectorstore import EmbeddingManager
from talentmatch.vectorstore.chroma_store import ChromaStore
from talentmatch.retrieval import RetrievalPipeline

print("=" * 60)
print("TalentMatch - Resume Ingestion & Search Demo")
print("=" * 60)

# Initialize components
print("\n[1/4] Initializing components...")
ingestion = IngestionPipeline()
embedding_manager = EmbeddingManager()
vector_store = ChromaStore(dimension=embedding_manager.dimension)

# Ingest resumes
print("\n[2/4] Ingesting resumes from data/resumes/...")
documents = ingestion.ingest_folder("./data/resumes", skip_errors=True)
print(f"     Loaded {len(documents)} resumes")

# Generate embeddings
print("\n[3/4] Generating embeddings...")
documents = embedding_manager.encode_documents(documents, fit_tfidf=True)

# Upsert to vector store
print("\n[4/4] Storing in ChromaDB...")
count = vector_store.upsert(documents)
print(f"     Stored {count} documents")

# Initialize retrieval
retrieval = RetrievalPipeline(
    vector_store=vector_store,
    embedding_manager=embedding_manager,
    use_query_expansion=False,  # Skip LLM calls for faster demo
    use_reranking=True,
)

# Run demo searches
print("\n" + "=" * 60)
print("DEMO SEARCH RESULTS")
print("=" * 60)

queries = [
    "Senior Financial Analyst with budget management experience",
    "Python developer with machine learning skills",
    "Marketing manager with digital marketing experience",
]

for query in queries:
    print(f"\n> Query: {query}")
    print("-" * 50)
    
    results = retrieval.search(query=query, rerank_top_k=3)
    
    if results:
        for i, r in enumerate(results, 1):
            print(f"\n  {i}. {r.filename}")
            print(f"     Score: {r.score:.3f}")
            if r.skills:
                print(f"     Skills: {', '.join(r.skills[:5])}")
    else:
        print("  No matches found")

print("\n" + "=" * 60)
print("[OK] Demo Complete!")
print("=" * 60)
