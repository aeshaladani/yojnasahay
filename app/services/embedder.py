from fastembed import TextEmbedding

_embedder = None

def get_embedder():
    global _embedder
    if _embedder is None:
        print("Loading embedder...")
        _embedder = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")
        print("Embedder loaded!")
    return _embedder

def embed(text: str):
    return list(get_embedder().embed([text]))[0].tolist()