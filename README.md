# Mini-RAG: A Minimal Retrieval-Augmented Generation Pipeline

A from-scratch RAG system built to understand — not just use — how retrieval-augmented
generation actually works under the hood, end to end: document loading, chunking,
embedding, similarity search, and grounded LLM generation.

## Why this exists

Most RAG tutorials wrap everything in a framework (LangChain, LlamaIndex) from line one,
which hides exactly the mechanics that matter: how chunking affects retrieval quality,
why cosine similarity is the right comparison, and what happens when retrieval gets it
wrong. This project intentionally builds each piece by hand first, so the tradeoffs are
understood, not just imported.

## Architecture
- **`src/document_loader.py`** — loads raw text and splits it into fixed-size chunks
- **`src/embeddings.py`** — embeds text using `sentence-transformers` (all-MiniLM-L6-v2,
  runs fully locally, no API cost) and retrieves the top-k most similar chunks via cosine
  similarity
- **`src/llm_client.py`** — calls Groq's Llama 3.3 70B API with graceful error handling
- **`src/rag_pipeline.py`** — orchestrates retrieval + generation into one function

## A real limitation I found and haven't fixed yet (on purpose, documented here)

The current chunking strategy splits text by a fixed character count, without regard for
word or sentence boundaries. In testing, this visibly corrupted retrieval: a chunk began
mid-word ("...ine learning algorithms..." instead of "Machine learning algorithms..."),
and the LLM faithfully reproduced that corruption in its answer. This is a well-known
real-world RAG failure mode — naive chunking degrades answer quality even when retrieval
correctly identifies the *right* general area of a document.

**Fix planned:** sentence-aware chunking with overlap, so no chunk cuts a sentence in half
and adjacent chunks share a small window of context.

## Another real tradeoff: single-chunk vs. top-k retrieval

Early version used `argmax` to retrieve only the single best-matching chunk. This risks
missing answers that span multiple chunks, and risks the LLM quietly filling gaps from its
own training knowledge instead of the source document — a subtle hallucination risk.
Current version retrieves the top-3 chunks by cosine similarity instead, trading a small
amount of noise for meaningfully better coverage.

## Run it

```bash
pip install -r requirements.txt
# create a .env file with: GROQ_API_KEY=your_key_here
python main.py
```

## Stack

- **`src/document_loader.py`** — loads raw text and splits it into fixed-size chunks
- **`src/embeddings.py`** — embeds text using `sentence-transformers` (all-MiniLM-L6-v2,
  runs fully locally, no API cost) and retrieves the top-k most similar chunks via cosine
  similarity
- **`src/llm_client.py`** — calls Groq's Llama 3.3 70B API with graceful error handling
- **`src/rag_pipeline.py`** — orchestrates retrieval + generation into one function

## A real limitation I found and haven't fixed yet (on purpose, documented here)

The current chunking strategy splits text by a fixed character count, without regard for
word or sentence boundaries. In testing, this visibly corrupted retrieval: a chunk began
mid-word ("...ine learning algorithms..." instead of "Machine learning algorithms..."),
and the LLM faithfully reproduced that corruption in its answer. This is a well-known
real-world RAG failure mode — naive chunking degrades answer quality even when retrieval
correctly identifies the *right* general area of a document.

**Fix planned:** sentence-aware chunking with overlap, so no chunk cuts a sentence in half
and adjacent chunks share a small window of context.

## Another real tradeoff: single-chunk vs. top-k retrieval

Early version used `argmax` to retrieve only the single best-matching chunk. This risks
missing answers that span multiple chunks, and risks the LLM quietly filling gaps from its
own training knowledge instead of the source document — a subtle hallucination risk.
Current version retrieves the top-3 chunks by cosine similarity instead, trading a small
amount of noise for meaningfully better coverage.

## Run it

```bash
pip install -r requirements.txt
# create a .env file with: GROQ_API_KEY=your_key_here
python main.py
```

## Stack

Python · sentence-transformers (local embeddings) · scikit-learn (cosine similarity) ·
Groq API (Llama 3.3 70B) · python-dotenv