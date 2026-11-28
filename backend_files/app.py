import os
from flask import Flask, request, jsonify
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from rag_utils import retrieve, rag

app = Flask(__name__)
if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY environment variable is required.")

embeddings = HuggingFaceEmbeddings(
    model_name="HarishMaths/Hotel-Policy-Embedding",
    model_kwargs={"device": "cpu"}, encode_kwargs={"normalize_embeddings": True})
vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)

def parse_request():
    data = request.get_json(silent=True) or {}
    query = str(data.get("query", "")).strip()
    if not query:
        return None, (jsonify({"error": "query is required"}), 400)
    try:
        k = max(1, min(int(data.get("k", 4)), 10))
    except (TypeError, ValueError):
        return None, (jsonify({"error": "k must be an integer"}), 400)
    return (data, query, k), None

def serialize(docs):
    return [{"content": d.page_content, "metadata": d.metadata} for d in docs]

@app.get("/")
def home():
    return "Welcome to the AuroraStay RAG API!"

@app.get("/health")
def health():
    return jsonify({"status": "ok", "vectors": vectorstore.index.ntotal})

@app.post("/v1/relevant_chunks")
def relevant_chunks():
    parsed, error = parse_request()
    if error:
        return error
    data, query, k = parsed
    return jsonify({"query": query, "k": k, "chunks": serialize(retrieve(query, k, vectorstore))})

@app.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    parsed, error = parse_request()
    if error:
        return error
    data, query, k = parsed
    answer, docs = rag(query, k, data.get("model_name", "gpt-4o-mini"),
        float(data.get("temperature", 0)), float(data.get("top_p", 1)),
        int(data.get("max_tokens", 512)), vectorstore)
    return jsonify({"query": query, "answer": answer, "chunks": serialize(docs)})

@app.post("/v1/answer")
def answer_only():
    parsed, error = parse_request()
    if error:
        return error
    data, query, k = parsed
    answer, _ = rag(query, k, data.get("model_name", "gpt-4o-mini"),
        float(data.get("temperature", 0)), float(data.get("top_p", 1)),
        int(data.get("max_tokens", 512)), vectorstore)
    return jsonify({"query": query, "answer": answer})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)
