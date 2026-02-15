from vector_store.faiss_store import FAISSVectorStore

def main():
    # Fake embeddings (3 vectors of dim 4)
    embeddings = [
        [0.1, 0.2, 0.3, 0.4],
        [0.5, 0.6, 0.7, 0.8],
        [0.9, 1.0, 1.1, 1.2]
    ]

    texts = [
        "This is chunk one",
        "This is chunk two",
        "This is chunk three"
    ]

    store = FAISSVectorStore(embedding_dim=4)
    store.add_documents(embeddings, texts)

    results = store.similarity_search([0.1, 0.2, 0.3, 0.4], top_k=2)

    print(results[0])

if __name__ == "__main__":
    main()
