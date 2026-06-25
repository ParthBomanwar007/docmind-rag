# DocMind — Document-Grounded Q&A using RAG

DocMind is a Retrieval-Augmented Generation (RAG) system that answers questions strictly from the content of an uploaded document — not from the LLM's general knowledge. It retrieves the most relevant passages, then generates an answer grounded in that retrieved context, with a built-in safeguard that refuses to answer when no relevant content is found.

## Features

- **PDF ingestion & chunking** — documents are split into overlapping chunks using LangChain's `RecursiveCharacterTextSplitter`, balancing context completeness against retrieval precision.
- **Semantic retrieval** — chunks are embedded using `sentence-transformers` (`all-MiniLM-L6-v2`) and compared against the query using cosine similarity.
- **Similarity threshold filtering** — retrieval enforces a minimum similarity score, preventing irrelevant chunks from being forced into context just to fill a fixed `top_k` quota.
- **Grounded generation** — retrieved chunks are passed to a local LLM (via [Ollama](https://ollama.com), running `llama3.2`) with an explicit instruction to answer only from provided context.
- **Hallucination guard** — if no chunk passes the similarity threshold, the system returns a clear "not found in document" response instead of querying the LLM at all.
- **Interactive UI** — built with Streamlit for PDF upload and natural-language Q&A.

## Architecture

```
PDF Upload
    │
    ▼
Text Extraction (pypdf)
    │
    ▼
Chunking (LangChain RecursiveCharacterTextSplitter)
    │
    ▼
Embedding (sentence-transformers: all-MiniLM-L6-v2)
    │
    ▼
Query ──► Cosine Similarity Search ──► Threshold Filter
    │
    ▼
Context-Grounded Prompt ──► Local LLM (Ollama / llama3.2)
    │
    ▼
Answer (or "not found in document" if no chunks pass threshold)
```

## Tech Stack

| Component | Tool |
|---|---|
| UI | Streamlit |
| PDF parsing | pypdf |
| Chunking | LangChain (`langchain-text-splitters`) |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Similarity search | Cosine similarity |
| LLM | Ollama (`llama3.2`, local inference) |

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/docmind.git
cd docmind

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install Ollama and pull the model
# Download from https://ollama.com/download
ollama pull llama3.2

# 4. Run the app
streamlit run app.py
```

## Usage

1. Upload a PDF through the web interface.
2. Ask a question about its content.
3. View the generated answer, grounded in the retrieved chunks.
4. If the document doesn't contain relevant information, the system explicitly says so rather than guessing.

## Design Decisions & Known Limitations

- **Fixed-size chunking** can occasionally split a single idea across two chunks. Overlap (50 characters) partially mitigates this, but information spanning multiple non-adjacent chunks may not always be retrieved together.
- **Similarity threshold (0.5)** was chosen based on empirical testing on sample documents; optimal thresholds may vary by document type and embedding model.
- **Local LLM inference** prioritizes cost (free) and data privacy (no data leaves the machine) over response speed and maximum answer quality, compared to a hosted frontier model API.

## Possible Extensions

- Display retrieved chunks and similarity scores in the UI for transparency.
- Add an LLM-based grounding/hallucination check on generated answers.
- Add a routing step to distinguish document questions from general questions.
- Swap local LLM for a hosted API (e.g., Claude, GPT) for higher-quality generation.
- Containerize with Docker for reproducible deployment.

## Author

Parth — B.Tech CSE (Cybersecurity), built as part of hands-on learning in RAG architecture, embeddings, and LLM application development.
