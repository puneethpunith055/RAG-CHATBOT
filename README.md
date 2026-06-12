# 📄 RAG Chatbot — Chat with Your Documents

An end-to-end **Retrieval-Augmented Generation (RAG)** chatbot that lets you upload
PDF documents and ask natural-language questions. Answers are grounded in the
uploaded content (not the LLM's general knowledge), with source citations and
a quantitative evaluation pipeline using **RAGAS**.

## 📸 Screenshots

### Chatbot Interface

![RAG Chatbot](Screenshots/Chatbot.jpeg)

### Application Screenshot

![Application](Screenshots/screenshot1.png)

## Architecture

```
PDF/TXT files
     │
     ▼
Document Loader (PyPDFLoader / TextLoader)
     │
     ▼
Text Chunking (RecursiveCharacterTextSplitter, 1000 tokens, 200 overlap)
     │
     ▼
Embeddings (sentence-transformers/all-MiniLM-L6-v2)
     │
     ▼
FAISS Vector Store  ◄────────────┐
     │                            │
     ▼                            │
Top-k Retrieval  ──────────────►  │
     │                            │
     ▼                            │
Prompt Construction (context + chat history + question)
     │
     ▼
LLM (gpt-4o-mini via OpenAI API)
     │
     ▼
Answer + Source Citations
```

## Features

- **Document ingestion**: PDF/TXT loading with configurable chunking strategy
- **Semantic search**: FAISS vector store with HuggingFace sentence-transformer embeddings
- **Grounded generation**: custom prompt template that instructs the LLM to answer
  only from retrieved context, reducing hallucination
- **Conversational memory**: supports multi-turn follow-up questions
- **Source citations**: every answer links back to the source document and page number
- **Evaluation suite**: RAGAS metrics (faithfulness, answer relevancy, context precision,
  context recall) to quantitatively measure pipeline quality
- **Web UI**: interactive Streamlit app with adjustable retrieval parameters

## Project Structure

```
rag-chatbot/
├── app.py                  # Streamlit web app
├── src/
│   ├── ingest.py            # CLI: load, chunk, embed, build FAISS index
│   └── rag_chain.py          # RAG chain: retrieval + generation + memory
├── evaluation/
│   ├── evaluate.py           # RAGAS evaluation script
│   └── testset.json          # Sample evaluation questions
├── data/                    # Place your source PDFs/TXT files here
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/<your-username>/rag-chatbot.git
cd rag-chatbot
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Set your OpenAI API key:

```bash
export OPENAI_API_KEY="your-key-here"   # Windows: set OPENAI_API_KEY=your-key-here
```

## Usage

### Option 1 — Streamlit web app (recommended)

```bash
streamlit run app.py
```

Then open the local URL, enter your API key in the sidebar, upload PDFs, click
**Process documents**, and start chatting.

### Option 2 — CLI

Build the index from documents placed in `data/`:

```bash
python src/ingest.py --data_dir data/ --index_dir faiss_index/
```

Chat from the terminal:

```bash
python src/rag_chain.py
```

### Evaluation

Edit `evaluation/testset.json` with questions and ground-truth answers relevant
to your documents, then run:

```bash
python evaluation/evaluate.py --index_dir faiss_index/ --testset evaluation/testset.json
```

This outputs faithfulness, answer relevancy, context precision, and context
recall scores to `evaluation/results.json` and `.csv`.

## Design Decisions

- **Chunk size (1000) / overlap (200)**: balances retrieval granularity against
  context fragmentation; tuned empirically against the evaluation set.
- **Local embeddings (MiniLM)**: avoids embedding API costs and works fully
  offline for the retrieval step; only generation calls the LLM API.
- **Custom grounding prompt**: explicitly instructs the model to decline when
  context is insufficient, reducing hallucination — measured via the
  `faithfulness` metric in evaluation.
- **FAISS over a managed vector DB**: simplest for a local/demo deployment;
  the retriever interface is abstracted so swapping to Pinecone/Chroma is a
  one-line change in `rag_chain.py`.

## Results

After running the evaluation pipeline on a sample document set:

| Metric | Score |
|---|---|
| Faithfulness | _fill in after running evaluate.py_ |
| Answer Relevancy | _fill in_ |
| Context Precision | _fill in_ |
| Context Recall | _fill in_ |

> Run `evaluation/evaluate.py` on your own documents and replace these
> placeholders with real numbers — this is the most important part for a
> resume/portfolio submission.

## Possible Extensions

- Swap FAISS for Pinecone/Chroma for persistent cloud-hosted vector storage
- Add hybrid search (keyword + semantic) for better recall
- Support DOCX, HTML, and CSV ingestion
- Replace OpenAI with a local LLM via Ollama for a fully offline pipeline
- Add a feedback loop (thumbs up/down) to build a fine-tuning dataset

## License

MIT
