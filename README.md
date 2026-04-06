# RAG Document Assistant

A RAG-powered document assistant that lets you upload PDFs and ask questions about them. Answers are grounded strictly in the document content, with source page citations shown for each response.

## How it works

1. PDFs are loaded and split into chunks of 1200 characters with 200 character overlap
2. Chunks are embedded using OpenAI embeddings and stored in a ChromaDB vector store
3. When a question is asked, the 6 most semantically similar chunks are retrieved
4. GPT-4o-mini answers using only the retrieved chunks as context

## Tech stack

- LangChain — RAG pipeline and document loading
- ChromaDB — local vector store
- OpenAI — embeddings and LLM
- Streamlit — UI

## Setup

1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Create a `.env` file with your OpenAI API key:
```
   OPENAI_API_KEY=your-key-here
```
4. Run the app: `streamlit run app.py`

## Design decisions

- **Chunk size 1200 / overlap 200** — large enough to preserve context within a paragraph, overlap ensures sentences at chunk boundaries aren't lost
- **k=6 retrieval** — balances retrieving enough context without exceeding the LLM's useful context window
- **Per-document filtering** — each document gets its own chat history and retrieval filter, so answers are always scoped to the selected document

## Future improvements

- Hybrid search combining vector search with BM25 keyword search
- Reranking retrieved chunks before passing to the LLM
- Streaming responses for faster perceived performance