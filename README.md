## Traditional_RAG (Learn RAG from zero)

This project is a **beginner-friendly, from-scratch** build of a PDF-based Vector RAG system.

We are building it incrementally. **Phase 1** is only about **PDF parsing**: extracting text while preserving **page numbers** (needed later for citations).

### Quickstart: run the complete app locally with Ollama (no API key)

This is the recommended end-to-end demo: **index → retrieve → answer + citations**, fully on your machine.

#### Prerequisites

- Python **3.13**
- Ollama installed (macOS download: `https://ollama.com/download`)

#### 1) Create venv + install dependencies

```bash
cd /Users/kalyani/Desktop/PythonStudy/Traditional_RAG

/opt/homebrew/bin/python3.13 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

#### 2) Start Ollama server WITH embeddings enabled

Open a new terminal/tab and run:

```bash
ollama serve --embeddings
```

Leave it running.

#### 3) Pull required models (1 chat model + 1 embedding model)

In another terminal/tab:

```bash
ollama pull llama3.1:latest
ollama pull nomic-embed-text
ollama list
```

#### 4) Index your PDF (creates embeddings + stores in local Qdrant)

```bash
source .venv/bin/activate
python -m pdf_rag index "documents/Leave-Policy.pdf" --provider ollama --collection leave_ollama --recreate-collection
```

#### 5) Ask (retrieval + sources)

```bash
python -m pdf_rag ask "Medical Leave?" --provider ollama --collection leave_ollama
```

#### 6) Ask + generate an LLM answer (Ollama)

```bash
python -m pdf_rag ask "Medical Leave?" --provider ollama --collection leave_ollama --generate-answer --llm ollama
```

Speed tips for demos:

```bash
python -m pdf_rag ask "Medical Leave?" --provider ollama --collection leave_ollama --top-k 3 --max-citations 2 --generate-answer --llm ollama
```

Troubleshooting:

- If you see “server does not support embeddings”: start Ollama with `ollama serve --embeddings`
- If you see “model 'nomic-embed-text' not found”: run `ollama pull nomic-embed-text`
- If you see “No relevant chunks found”: re-index, and ensure you query the same `--collection` and `--provider`

### Phase 1: Setup + run PDF text extraction

Create and activate a virtual environment:

```bash
# On your machine, `python3` is 3.14 (very new). Use Python 3.13 for best package support:
/opt/homebrew/bin/python3.13 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run Phase 1 on a PDF:

```bash
python -m pdf_rag.phase1_pdf_parsing documents/sample_policy.pdf
```

Or run it on your own PDF:

```bash
python -m pdf_rag.phase1_pdf_parsing path/to/your.pdf
```

### Phase 2: Chunking (split extracted text into pieces)

Run chunking with defaults:

```bash
python -m pdf_rag.phase2_chunking documents/sample_policy.pdf
```

Try different chunk sizes/overlap:

```bash
python -m pdf_rag.phase2_chunking documents/sample_policy.pdf --chunk-size-words 20 --chunk-overlap-words 5
python -m pdf_rag.phase2_chunking documents/sample_policy.pdf --chunk-size-words 40 --chunk-overlap-words 10
```

### Phase 3: Embeddings (chunks -> vectors) + similarity

Run Phase 3 with the local hash embedder (no API key, good for learning):

```bash
python -m pdf_rag.phase3_embeddings documents/sample_policy.pdf --provider hash --chunk-size-words 20 --chunk-overlap-words 5
```

Run Phase 3 with real semantic embeddings (requires OpenAI key):

```bash
# 1) Copy .env.example to .env and add OPENAI_API_KEY
# 2) Then:
python -m pdf_rag.phase3_embeddings documents/sample_policy.pdf --provider openai --chunk-size-words 20 --chunk-overlap-words 5
```

### Phase 4: Vector database (store vectors + metadata, then search)

Run Phase 4 with local Qdrant (no server/Docker needed) using the hash embedder:

```bash
python -m pdf_rag.phase4_vector_db documents/sample_policy.pdf --provider hash --top-k 3
```

Run Phase 4 with OpenAI embeddings (requires `OPENAI_API_KEY` in `.env`):

```bash
python -m pdf_rag.phase4_vector_db documents/sample_policy.pdf --provider openai --top-k 3
```

### Phase 5: Document ingestion (index a PDF into the vector DB)

Index a PDF (hash embedder, no API key):

```bash
python -m pdf_rag.phase5_ingestion documents/sample_policy.pdf --provider hash --collection rag_chunks
```

Run it again to see duplicate detection (same file hash => skipped):

```bash
python -m pdf_rag.phase5_ingestion documents/sample_policy.pdf --provider hash --collection rag_chunks
```

Index with real embeddings (requires `OPENAI_API_KEY` in `.env`):

```bash
python -m pdf_rag.phase5_ingestion documents/sample_policy.pdf --provider openai --collection rag_chunks
```

### Phase 6: Semantic retrieval (question -> query embedding -> top-k chunks)

Ask a question (must use same provider as ingestion):

```bash
python -m pdf_rag.phase6_retrieval --collection rag_chunks --provider hash "How many days of annual leave can an employee take?"
```

Optional: filter retrieval to one PDF filename:

```bash
python -m pdf_rag.phase6_retrieval --collection rag_chunks --provider hash --filter-filename sample_policy.pdf "What is the work from home policy?"
```

### Phase 8: Source citations (build sources from metadata)

Print sources (filename + page + chunk) for a question:

```bash
python -m pdf_rag.phase8_citations --collection rag_chunks --provider hash "How many days of annual leave can an employee take?"
```

Limit to a single PDF:

```bash
python -m pdf_rag.phase8_citations --collection rag_chunks --provider hash --filter-filename sample_policy.pdf "What is the work from home policy?"
```

### Phase 9: Complete CLI app (index + ask)

Index a PDF:

```bash
python -m pdf_rag index documents/sample_policy.pdf --provider hash --collection rag_chunks
```

Ask a question (retrieval + sources):

```bash
python -m pdf_rag ask "What is the work from home policy?" --provider hash --collection rag_chunks
```

Ask + generate an LLM answer (requires `OPENAI_API_KEY` and `--provider openai`):

```bash
# Index with OpenAI embeddings first (into a fresh collection name recommended):
python -m pdf_rag index documents/sample_policy.pdf --provider openai --collection rag_chunks_openai --recreate-collection

# Then ask and generate:
python -m pdf_rag ask "How many days of annual leave can an employee take?" --provider openai --collection rag_chunks_openai --generate-answer --show-prompt
```

### Phase 10: Support more file formats (TXT + Markdown)

We added a multi-format loader (`pdf_rag/document_loader.py`) that makes different parsers
return the same shape:

- **Input**: file path (`.pdf`, `.txt`, `.md`)
- **Output**: a list of text units with metadata (same fields for all formats)

How citations work:
- **PDF**: `location_label = "page N"`
- **TXT**: `location_label = "file"`
- **Markdown**: `location_label = "heading: <heading text>"`

Index a TXT file:

```bash
python -m pdf_rag index documents/sample_notes.txt --provider hash --collection rag_chunks
```

Index a Markdown file (citations will use headings):

```bash
python -m pdf_rag index documents/sample_handbook.md --provider hash --collection rag_chunks
python -m pdf_rag.phase8_citations --collection rag_chunks --provider hash --filter-filename sample_handbook.md "How many days of annual leave do employees get?"
```

# Traditional_RAG
