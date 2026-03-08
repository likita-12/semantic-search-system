import chromadb

# create client
client = chromadb.Client()

# create collection
collection = client.create_collection(name="news_collection")


def store_embeddings(documents, embeddings, batch_size=5000):

    total = len(documents)

    for i in range(0, total, batch_size):

        batch_docs = documents[i:i+batch_size]
        batch_emb = embeddings[i:i+batch_size]
        batch_ids = [str(x) for x in range(i, i+len(batch_docs))]

        collection.add(
            documents=batch_docs,
            embeddings=batch_emb.tolist(),
            ids=batch_ids
        )

        print(f"Stored batch {i} to {i+len(batch_docs)}")


def search(query_embedding, k=3):

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=k
    )

    return results