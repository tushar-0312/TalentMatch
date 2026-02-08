"""
TalentMatch Search Demo - Using already ingested resumes
"""
import sys
sys.path.insert(0, '.')

from talentmatch.vectorstore import EmbeddingManager
from talentmatch.vectorstore.chroma_store import ChromaStore
from talentmatch.retrieval import RetrievalPipeline

print("=" * 60)
print("TalentMatch - Search Demo")
print("=" * 60)

# Initialize components
print("\nInitializing...")
embedding_manager = EmbeddingManager()
vector_store = ChromaStore(dimension=embedding_manager.dimension)

stats = vector_store.get_stats()
print(f"Vector store: {stats['total_count']} documents")

# Initialize retrieval
retrieval = RetrievalPipeline(
    vector_store=vector_store,
    embedding_manager=embedding_manager,
    use_query_expansion=False,  # Skip LLM calls
    use_reranking=True,
)

# Run demo searches
print("\n" + "=" * 60)
print("SEARCH RESULTS")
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
