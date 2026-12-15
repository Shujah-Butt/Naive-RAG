import os
from pathlib import Path
import tempfile
import streamlit as st
from src.naive_rag import NaiveRAG

st.set_page_config(
    page_title="Naive RAG Explorer",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Naive RAG Explorer")
st.caption("Classic Retrieval-Augmented Generation: Fixed Chunking → TF-IDF Vector Index → Top-K Cosine Retrieval → Grounded Synthesis")

with st.sidebar:
    st.header("Chunking & Retrieval")
    chunk_size = st.slider("Chunk Size (characters)", min_value=120, max_value=600, value=240, step=20)
    chunk_overlap = st.slider("Chunk Overlap (characters)", min_value=0, max_value=150, value=30, step=10)
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=6, value=3)

    st.divider()
    st.subheader("Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload .txt or .md files (optional)",
        type=["txt", "md"],
        accept_multiple_files=True,
    )

    st.divider()
    st.subheader("LLM Synthesis (Optional)")
    default_key = ""
    try:
        default_key = st.secrets.get("OPENAI_API_KEY", "")
    except Exception:
        default_key = os.getenv("OPENAI_API_KEY", "")

    api_key = st.text_input(
        "OpenAI API Key (leave blank for extractive mode)",
        type="password",
        value=default_key,
    )
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key


@st.cache_resource(show_spinner="Indexing document chunks...")
def load_naive_rag(
    chunk_size: int,
    chunk_overlap: int,
    file_payloads: tuple[tuple[str, bytes], ...],
) -> NaiveRAG:
    rag = NaiveRAG(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    base_dir = Path(__file__).resolve().parent

    if file_payloads:
        with tempfile.TemporaryDirectory() as tmp_dir:
            for name, content in file_payloads:
                path = Path(tmp_dir) / name
                path.write_bytes(content)
                rag.load_document(path)
    else:
        rag.load_document(base_dir / "data" / "notes.txt")

    rag.index_chunks()
    return rag


payloads = tuple((f.name, f.getvalue()) for f in uploaded_files) if uploaded_files else ()
rag = load_naive_rag(chunk_size, chunk_overlap, payloads)

# Metrics Summary
m1, m2, m3 = st.columns(3)
m1.metric("Architecture", "Naive RAG (TF-IDF + Cosine)")
m2.metric("Indexed Chunks", len(rag.chunks))
m3.metric("Top-K Window", top_k)

with st.expander("View Indexed Chunks", expanded=False):
    for c in rag.chunks:
        st.markdown(f"**`{c.chunk_id}`** — Source: `{c.source}` ({len(c.content)} chars)")
        st.write(c.content)
        st.divider()

st.subheader("Query the Knowledge Base")
query = st.text_input(
    "Enter your question:",
    value="How does Naive RAG retrieve chunks and generate responses?",
)

if st.button("Run Naive RAG", type="primary") and query.strip():
    with st.spinner("Retrieving top-k chunks and generating answer..."):
        hits = rag.retrieve(query.strip(), top_k=top_k)
        response = rag.generate(query.strip(), top_k=top_k)

    st.markdown("### Generated Response")
    st.success(response)

    st.markdown("### Retrieved Chunks & Similarity Scores")
    for rank, (chunk, score) in enumerate(hits, start=1):
        with st.container(border=True):
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"**Rank #{rank} — `{chunk.chunk_id}`** (`{chunk.source}`)")
            c2.markdown(f"**Cosine:** `{score:.4f}`")
            st.write(chunk.content)