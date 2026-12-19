import os
import time
import requests
import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from prometheus_client import Counter, Histogram, start_http_server

st.set_page_config(page_title="Real Estate LLM Assistant", layout="wide")

CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "real_estate_docs")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
MLFLOW_SERVING_URL = os.getenv("MLFLOW_SERVING_URL", "http://localhost:5001/invocations")
QWEN_MODEL_ID = os.getenv("QWEN_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
METRICS_PORT = int(os.getenv("METRICS_PORT", "9101"))

@st.cache_resource
def init_metrics():
    try:
        start_http_server(METRICS_PORT)
    except OSError:
        pass
    return (
        Counter("rag_queries_total", "Total RAG queries", ["status"]),
        Histogram("rag_query_latency_seconds", "RAG query latency"),
    )

QUERY_COUNTER, QUERY_LATENCY = init_metrics()

@st.cache_resource
def load_embedder():
    return SentenceTransformer(EMBED_MODEL)

@st.cache_resource
def load_collection():
    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    return client.get_or_create_collection(name=COLLECTION_NAME)

@st.cache_resource
def load_hf_qwen():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        QWEN_MODEL_ID, torch_dtype=dtype, device_map="auto", trust_remote_code=True
    )
    return tokenizer, model

def ask_qwen(prompt: str) -> str:
    try:
        payload = {"dataframe_split": {"columns": ["prompt"], "data": [[prompt]]}}
        resp = requests.post(MLFLOW_SERVING_URL, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and "predictions" in data:
            return str(data["predictions"][0])
        return str(data)
    except Exception:
        import torch

        tokenizer, model = load_hf_qwen()
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen_ids = model.generate(
                **inputs, max_new_tokens=256, temperature=0.2, do_sample=True
            )
        text = tokenizer.decode(
            gen_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        return text.strip()

st.title("Real Estate RAG Assistant (Qwen 1.5B + ChromaDB)")
query = st.text_input("Ask a question about the 5-page Real Estate PDF:")

if st.button("Submit Query") and query.strip():
    start_t = time.time()
    with st.spinner("Retrieving context and generating answer..."):
        embedder = load_embedder()
        collection = load_collection()

        q_emb = embedder.encode([query], normalize_embeddings=True).tolist()
        results = collection.query(
            query_embeddings=q_emb,
            n_results=4,
            include=["documents", "metadatas", "distances"],
        )

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        if not docs or (dists and min(dists) > 1.35):
            QUERY_COUNTER.labels(status="refusal").inc()
            QUERY_LATENCY.observe(time.time() - start_t)
            st.warning(
                "Refusal: The provided 5-page real estate PDF does not contain enough information to answer this question."
            )
            st.stop()

        context_blocks = []
        citations = []
        for doc, meta in zip(docs, metas):
            page = meta.get("page", "?")
            citations.append(f"Page {page}")
            context_blocks.append(f"[Page {page}] {doc}")

        prompt = (
            "Answer strictly using the context below from the 5-page real estate PDF. "
            "If the answer is not explicitly in the context, reply with 'REFUSAL: Information not found in PDF.' "
            "Always cite page numbers.\n\n"
            f"Context:\n" + "\n\n".join(context_blocks) + f"\n\nQuestion: {query}\nAnswer:"
        )

        try:
            answer = ask_qwen(prompt)
            QUERY_COUNTER.labels(status="success").inc()
        except Exception as e:
            QUERY_COUNTER.labels(status="error").inc()
            st.error(f"Model error: {e}")
            st.stop()

        QUERY_LATENCY.observe(time.time() - start_t)
        st.subheader("Answer")
        st.write(answer)
        st.subheader("PDF Citations")
        st.write(", ".join(sorted(set(citations))))
