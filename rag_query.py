# rag_query.py
import requests
from typing import List
import chromadb

# Ollama API base
OLLAMA_BASE = "http://localhost:11434/api"
PHI3_MODEL = "phi3:mini"

# -------------------------------
# Chroma DB setup
# -------------------------------
client = chromadb.Client()
collection = client.get_or_create_collection(name="docs")

# -------------------------------
# Retrieval
# -------------------------------
def retrieve_docs(query: str, top_k: int = 3) -> List[str]:
    """
    Retrieve top-k documents from Chroma based on cosine similarity.
    """
    results = collection.query(query_texts=[query], n_results=top_k)
    # results['documents'] is a list of lists
    docs = results['documents'][0] if results['documents'] else []
    return docs

# -------------------------------
# Generation
# -------------------------------
def generate_answer(context_docs: List[str], question: str) -> str:
    """
    Generate answer from Phi-3-mini using retrieved docs as context.
    """
    # Combine context into a single prompt
    context_text = "\n".join(context_docs)
    prompt = f"Context:\n{context_text}\n\nQuestion: {question}\nAnswer:"
    
    try:
        resp = requests.post(f"{OLLAMA_BASE}/generate", json={
            "model": PHI3_MODEL,
            "prompt": prompt,
            "max_tokens": 300
        })
        data = resp.json()
        # Ollama may return streaming or single field
        if "completion" in data:
            return data["completion"]
        elif "text" in data:
            return data["text"]
        else:
            return str(data)
    except Exception as e:
        return f"❌ Generation failed: {e}"

# -------------------------------
# Example usage
# -------------------------------
if __name__ == "__main__":
    question = "What is Retrieval-Augmented Generation (RAG)?"
    docs = retrieve_docs(question)
    if not docs:
        print("⚠️ No documents found in vector store!")
    else:
        print(f"🔍 Retrieved {len(docs)} documents for context.")
    answer = generate_answer(docs, question)
    print("\n📝 RAG Answer:\n", answer)
