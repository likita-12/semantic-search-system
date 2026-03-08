from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

def embed_documents(documents):

    embeddings = model.encode(
        documents,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    return embeddings


def embed_query(query):

    embedding = model.encode(
        query,
        convert_to_numpy=True
    )

    return embedding