import os
from langchain_openai import ChatOpenAI

SYSTEM_POLICY = ("You are AuroraStay's internal hotel-policy assistant. Use only retrieved context. "
"Never invent property rules, fees, deadlines, exceptions or promises. If evidence is insufficient, "
"ambiguous or conflicting, say the documents do not contain enough information and recommend manual lookup. "
"Preserve local property time and rate-plan conditions. Cite source document and chunk ID.")

def retrieve(query, k, vectorstore):
    return vectorstore.similarity_search(query, k=k)

def generate(query, docs, model):
    context = "\n\n".join(
        f"[SOURCE: {d.metadata.get('source_file', d.metadata.get('source','unknown'))}; CHUNK: {d.metadata.get('chunk_id','n/a')}]\n{d.page_content}"
        for d in docs)
    prompt = f"{SYSTEM_POLICY}\n\nQUESTION:\n{query}\n\nPOLICY CONTEXT:\n{context}\n\nAnswer:"
    return model.invoke(prompt).content

def rag(query, k, model_name, temperature, top_p, max_tokens, vectorstore):
    docs = retrieve(query, k, vectorstore)
    kwargs = {"model": model_name, "temperature": temperature, "top_p": top_p,
              "max_tokens": max_tokens, "api_key": os.environ["OPENAI_API_KEY"]}
    if os.getenv("OPENAI_API_BASE"):
        kwargs["base_url"] = os.getenv("OPENAI_API_BASE")
    model = ChatOpenAI(**kwargs)
    return generate(query, docs, model), docs
