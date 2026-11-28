import os, requests, streamlit as st

st.set_page_config(page_title="AuroraStay Policy Assistant", page_icon="🏨", layout="wide")
st.title("🏨 AuroraStay | Internal Policy Assistant")
st.caption("Answers are grounded in approved policy documents. Verify sources before communicating policy to a guest.")
backend = os.getenv("BACKEND_URL", "http://localhost:7860").rstrip("/")

with st.sidebar:
    st.header("Retrieval settings")
    k = st.slider("Relevant chunks", 1, 10, 4)
    mode = st.radio("Response mode", ["Answer + sources", "Answer only"])
    st.info("Unclear or unsupported questions should be escalated for manual lookup.")

question = st.text_area("Ask a hotel policy question", placeholder="Example: What is the pet fee at this property?")
if st.button("Find answer", type="primary", disabled=not question.strip()):
    endpoint = "/v1/answer_with_relevant_chunks" if mode == "Answer + sources" else "/v1/answer"
    try:
        with st.spinner("Searching policy documents..."):
            response = requests.post(backend + endpoint,
                json={"query": question, "k": k, "model_name": "gpt-4o-mini",
                      "temperature": 0.0, "top_p": 1.0, "max_tokens": 512}, timeout=150)
        response.raise_for_status()
        result = response.json()
        st.subheader("Policy answer")
        st.write(result.get("answer", "No answer returned."))
        if mode == "Answer + sources":
            st.subheader("Supporting policy passages")
            for i, chunk in enumerate(result.get("chunks", []), 1):
                meta = chunk.get("metadata", {})
                with st.expander(f"Source {i}: {meta.get('source_file', meta.get('source', 'Policy document'))}"):
                    st.caption("Chunk ID: " + str(meta.get("chunk_id", "not provided")))
                    st.write(chunk.get("content", ""))
        st.warning("Confirm property, reservation channel and booking confirmation where relevant.")
    except requests.RequestException as exc:
        st.error(f"Could not reach policy service: {exc}")
