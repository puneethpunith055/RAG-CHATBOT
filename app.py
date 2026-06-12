"""
app.py
------
Streamlit interface for the RAG chatbot.

Run with:
    streamlit run app.py
"""

import os
import tempfile
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from src.rag_chain import build_rag_chain, ask


st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="wide")
st.title("📄 RAG Chatbot — Chat with your documents")

with st.sidebar:
    st.header("Setup")

    api_key = st.text_input("OpenAI API key", type="password",
                             value=os.environ.get("OPENAI_API_KEY", ""))
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key

    k = st.slider("Number of chunks to retrieve (k)", min_value=1, max_value=10, value=4)
    chunk_size = st.slider("Chunk size", min_value=200, max_value=2000, value=1000, step=100)
    chunk_overlap = st.slider("Chunk overlap", min_value=0, max_value=500, value=200, step=50)

    uploaded_files = st.file_uploader(
        "Upload PDF documents", type=["pdf"], accept_multiple_files=True
    )

    build_btn = st.button("Process documents")


@st.cache_resource(show_spinner=False)
def _build_index(file_bytes_list, chunk_size, chunk_overlap):
    """Build a FAISS index from uploaded PDF bytes. Cached per unique input."""
    documents = []
    for file_bytes, name in file_bytes_list:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        for d in docs:
            d.metadata["source"] = name
        documents.extend(docs)
        os.unlink(tmp_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store, len(chunks)


if "chain" not in st.session_state:
    st.session_state.chain = None
if "messages" not in st.session_state:
    st.session_state.messages = []

if build_btn:
    if not api_key:
        st.sidebar.error("Please enter your OpenAI API key.")
    elif not uploaded_files:
        st.sidebar.error("Please upload at least one PDF.")
    else:
        with st.spinner("Processing documents and building index..."):
            file_bytes_list = [(f.read(), f.name) for f in uploaded_files]
            vector_store, n_chunks = _build_index(file_bytes_list, chunk_size, chunk_overlap)
            st.session_state.chain = build_rag_chain(vector_store, k=k)
            st.session_state.messages = []
        st.sidebar.success(f"Indexed {n_chunks} chunks from {len(uploaded_files)} file(s).")

# Chat interface
if st.session_state.chain is None:
    st.info("Upload PDFs and click **Process documents** in the sidebar to start chatting.")
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Sources"):
                    for src in msg["sources"]:
                        st.markdown(f"- **{src['source']}**, page {src['page']}")

    user_query = st.chat_input("Ask a question about your documents...")
    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = ask(st.session_state.chain, user_query)
                answer = result["answer"]
                sources = [
                    {"source": d.metadata.get("source", "unknown"),
                     "page": d.metadata.get("page", "?")}
                    for d in result["source_documents"]
                ]
                st.markdown(answer)
                if sources:
                    with st.expander("Sources"):
                        for src in sources:
                            st.markdown(f"- **{src['source']}**, page {src['page']}")

        st.session_state.messages.append({
            "role": "assistant", "content": answer, "sources": sources
        })
