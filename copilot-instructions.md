# Project: Reliable RAG (baseline RAG first, hallucination detection later)

## Goal
Build a vanilla RAG system over PDF documents. This is the BASELINE for a
research project on hallucination detection. Do NOT add any claim
verification, NLI, or hallucination logic yet.

## Stack (do not change without asking)
- Python 3.11, FastAPI, Uvicorn
- PDF parsing: PyMuPDF (fitz)
- Embeddings: sentence-transformers, default BAAI/bge-small-en-v1.5
- Vector index: FAISS (IndexFlatIP with normalized vectors)
- LLM: local model through Ollama (default qwen3:4b), behind an interface
- Config: pydantic-settings + .env
- Tests: pytest
- No LangChain, no LlamaIndex. Write plain, readable Python.

## Architecture rules
- Modular: one responsibility per module under src/rag/
- Every module communicates through typed data (pydantic models / dataclasses)
- Modules must NOT import from each other's internals; they only use the
  shared schemas in src/rag/schemas.py
- LLM and embedder sit behind small abstract interfaces so they can be swapped
- All settings (model names, chunk size, overlap, top_k, paths) live in
  config, never hard-coded
- Reproducibility: LLM temperature 0, fixed seeds, log model names and
  config values with every run
- Every chunk keeps metadata: doc_name, page_number, chunk_id, text

## Code rules
- Type hints and docstrings on every function
- Real executable code, no pseudocode, no placeholder TODOs
- Handle errors explicitly (empty pages, corrupt PDFs, missing files, LLM down)
- Use the logging module, not print
- Write pytest tests for every module you create

## Working rules
- Build ONE layer at a time, then STOP and tell me how to run and test it
- Never modify earlier layers unless I ask; if you must, explain why
- After each layer, list: files created/changed, run commands, test commands,
  expected output, known limitations
- If something is unclear, ask me instead of guessing