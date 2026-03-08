from fastapi import FastAPI
from pydantic import BaseModel

from app.dataset_loader import load_dataset
from app.embedding import embed_documents, embed_query
from app.vector_store import store_embeddings, search
from app.clustering import fuzzy_cluster
from app.cache import SemanticCache


app = FastAPI()

documents, labels = load_dataset()

embeddings = embed_documents(documents)

store_embeddings(documents, embeddings)

centers, memberships = fuzzy_cluster(embeddings)

cache = SemanticCache()


class QueryRequest(BaseModel):
    query: str


@app.post("/query")
def query_system(request: QueryRequest):

    query = request.query

    query_embedding = embed_query(query)

    hit, entry, sim = cache.lookup(query_embedding)

    if hit:

        return {
            "query": query,
            "cache_hit": True,
            "matched_query": entry["query"],
            "similarity_score": float(sim),
            "result": entry["result"],
            "dominant_cluster": entry["cluster"]
        }

    results = search(query_embedding)

    result_text = results["documents"][0][0]

    dominant_cluster = 0

    cache.add(query, query_embedding, result_text, dominant_cluster)

    return {
        "query": query,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": None,
        "result": result_text,
        "dominant_cluster": dominant_cluster
    }


@app.get("/cache/stats")
def cache_stats():
    return cache.stats()


@app.delete("/cache")
def clear_cache():
    cache.clear()
    return {"message": "Cache cleared"}