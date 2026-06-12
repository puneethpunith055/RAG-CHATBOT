"""
rag_chain.py
------------
Builds the Retrieval-Augmented Generation chain:
  - Loads a persisted FAISS vector store
  - Retrieves top-k relevant chunks for a query
  - Constructs a grounded prompt and calls the LLM
  - Supports multi-turn conversational memory
  - Returns answer + source documents for citation
"""

import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate


CUSTOM_PROMPT_TEMPLATE = """You are a helpful assistant answering questions based only on the
provided context. If the answer is not contained in the context, say
"I don't have enough information in the provided documents to answer that."
Do not make up information.

Context:
{context}

Chat History:
{chat_history}

Question: {question}

Answer:"""


def load_vector_store(index_dir: str = "faiss_index/",
                       embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Load a previously saved FAISS index from disk."""
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)
    vector_store = FAISS.load_local(
        index_dir, embeddings, allow_dangerous_deserialization=True
    )
    return vector_store


def build_rag_chain(vector_store, k: int = 4, model_name: str = "gpt-4o-mini", temperature: float = 0.0):
    """
    Build a ConversationalRetrievalChain.

    Args:
        vector_store: a loaded FAISS index
        k: number of chunks to retrieve per query
        model_name: OpenAI chat model (set OPENAI_API_KEY env var)
        temperature: LLM temperature (0.0 = deterministic / grounded)
    """
    llm = ChatOpenAI(model=model_name, temperature=temperature)

    retriever = vector_store.as_retriever(search_kwargs={"k": k})

    memory = ConversationBufferMemory(
        memory_key="chat_history", return_messages=True, output_key="answer"
    )

    prompt = PromptTemplate(
        template=CUSTOM_PROMPT_TEMPLATE,
        input_variables=["context", "chat_history", "question"],
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": prompt},
    )
    return chain


def ask(chain, question: str):
    """
    Run a query through the RAG chain.

    Returns:
        dict with keys: 'answer', 'source_documents'
    """
    result = chain.invoke({"question": question})
    return {
        "answer": result["answer"],
        "source_documents": result.get("source_documents", []),
    }


if __name__ == "__main__":
    # Quick CLI test
    if not os.environ.get("OPENAI_API_KEY"):
        raise EnvironmentError("Set OPENAI_API_KEY environment variable before running.")

    vs = load_vector_store("faiss_index/")
    chain = build_rag_chain(vs)

    print("RAG chatbot ready. Type 'exit' to quit.")
    while True:
        query = input("\nYou: ")
        if query.lower() in ("exit", "quit"):
            break
        response = ask(chain, query)
        print(f"\nBot: {response['answer']}")
        print("\nSources:")
        for i, doc in enumerate(response["source_documents"], 1):
            src = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "")
            print(f"  [{i}] {src} (page {page})")
