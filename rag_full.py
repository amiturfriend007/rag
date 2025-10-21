# rag_full.py
import requests
from typing import List
import chromadb
import json

# Optional fallback embeddings
try:
    from sentence_transformers import SentenceTransformer
    fallback_embedder = SentenceTransformer("all-MiniLM-L6-v2")
except ImportError:
    fallback_embedder = None

OLLAMA_BASE = "http://localhost:11434/api"
PHI3_MODEL = "phi3:mini"

# -------------------------------
# Chroma DB setup
# -------------------------------
client = chromadb.Client()
collection = client.get_or_create_collection(name="docs")

# -------------------------------
# Embeddings function
# -------------------------------
def get_embeddings(texts: List[str], model: str = "mxbai-embed-large") -> List[List[float]]:
    try:
        resp = requests.post(f"{OLLAMA_BASE}/embeddings", json={
            "model": model,
            "input": texts
        })
        data = resp.json()
        if "embedding" in data and data["embedding"]:
            return [data["embedding"]]  # wrap single embedding
        elif "embeddings" in data and data["embeddings"]:
            return data["embeddings"]
        else:
            raise ValueError("Empty embedding from Ollama")
    except Exception as e:
        print(f"⚠️ Ollama embedding failed: {e}")
        if fallback_embedder is not None:
            return fallback_embedder.encode(texts).tolist()
        else:
            raise RuntimeError("No embedding available. Install sentence-transformers.")

# -------------------------------
# Add documents to vector store
# -------------------------------
def add_docs_to_store(doc_texts: List[str], metadatas: List[dict]):
    embeddings = get_embeddings(doc_texts)
    ids = [f"doc_{i}" for i in range(len(doc_texts))]
    collection.add(documents=doc_texts, metadatas=metadatas, ids=ids, embeddings=embeddings)
    print(f"✅ Added {len(doc_texts)} documents to Chroma.")

# -------------------------------
# Retrieval function
# -------------------------------
def retrieve_docs(query: str, top_k: int = 3) -> List[str]:
    results = collection.query(query_texts=[query], n_results=top_k)
    docs = results['documents'][0] if results['documents'] else []
    return docs

# -------------------------------
# Generation function
# -------------------------------
def generate_answer(context_docs: List[str], question: str) -> str:
    context_text = "\n".join(context_docs)
    prompt = f"Context:\n{context_text}\n\nQuestion: {question}\nAnswer:"

    try:
        resp = requests.post(
            f"{OLLAMA_BASE}/generate",
            json={
                "model": PHI3_MODEL,
                "prompt": prompt,
                "max_tokens": 300
            },
            stream=True  # important for streaming responses
        )

        answer_parts = []

        for line in resp.iter_lines():
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "response" in obj:
                    answer_parts.append(obj["response"])
                if obj.get("done"):
                    break
            except json.JSONDecodeError:
                # fallback: ignore lines that are not JSON
                continue

        return "".join(answer_parts).strip()

    except Exception as e:
        return f"❌ Generation failed: {e}"

# -------------------------------
# Interactive session
# -------------------------------
def main():
    print("=== RAG System Interactive ===")
    while True:
        print("\nOptions:")
        print("1. Add documents")
        print("2. Ask question")
        print("3. Exit")
        choice = input("Enter choice: ").strip()
        
        if choice == "1":
            texts_input = input("Enter documents (separate by |||): ").strip()
            texts = [t.strip() for t in texts_input.split("|||")]
            metas = [{"title": f"Doc {i}"} for i in range(len(texts))]
            add_docs_to_store(texts, metas)
        elif choice == "2":
            question = input("Enter your question: ").strip()
            docs = retrieve_docs(question)
            if not docs:
                print("⚠️ No documents found!")
            else:
                print(f"🔍 Retrieved {len(docs)} docs for context.")
            answer = generate_answer(docs, question)
            print("\n📝 RAG Answer:\n", answer)
        elif choice == "3":
            print("Exiting...")
            break
        else:
            print("Invalid choice!")

if __name__ == "__main__":
    main()
