# embed.py
import requests
from typing import List
import chromadb

# Optional: local embedding fallback
try:
    from sentence_transformers import SentenceTransformer
    fallback_embedder = SentenceTransformer("all-MiniLM-L6-v2")
except ImportError:
    fallback_embedder = None

OLLAMA_BASE = "http://localhost:11434/api"

# -------------------------------
# Function to get embeddings
# -------------------------------
def get_embeddings(texts: List[str], model: str = "mxbai-embed-large") -> List[List[float]]:
    """
    Try Ollama embeddings first. If it fails or returns empty, fallback to sentence-transformers.
    Returns list of vectors, one per input text.
    """
    try:
        resp = requests.post(f"{OLLAMA_BASE}/embeddings", json={
            "model": model,
            "input": texts
        })
        data = resp.json()
        # Ollama returns either {"embedding": [...]} for single or {"embeddings": [...]} for batch
        if "embedding" in data and data["embedding"]:
            return [data["embedding"]]  # wrap single embedding in a list
        elif "embeddings" in data and data["embeddings"]:
            return data["embeddings"]
        else:
            print("⚠️ Ollama returned empty embedding, falling back...")
            raise ValueError("Empty embedding")
    except Exception as e:
        print(f"⚠️ Ollama embedding failed: {e}")
        if fallback_embedder is not None:
            return fallback_embedder.encode(texts).tolist()
        else:
            raise RuntimeError("No fallback embedder available. Install sentence-transformers.")

# -------------------------------
# Chroma DB setup
# -------------------------------
client = chromadb.Client()
collection = client.get_or_create_collection(name="docs")

def add_docs_to_store(doc_texts: List[str], metadatas: List[dict]):
    """
    Embed documents and store in Chroma vector DB.
    """
    embeddings = get_embeddings(doc_texts)
    ids = [f"doc_{i}" for i in range(len(doc_texts))]
    collection.add(documents=doc_texts, metadatas=metadatas, ids=ids, embeddings=embeddings)
    print(f"✅ Added {len(doc_texts)} documents to Chroma.")

# -------------------------------
# Example usage
# -------------------------------
if __name__ == "__main__":
    texts = ["This is document A.", "This is document B."]
    metas = [{"title": "A"}, {"title": "B"}]
    add_docs_to_store(texts, metas)
