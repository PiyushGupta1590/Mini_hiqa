# mini-HiQA

**Lightweight open-source implementation of the HiQA hierarchical RAG pipeline.**

Inspired by: *HiQA: A Hierarchical Contextual Augmentation RAG for Massive Documents QA*

This implementation strictly mirrors the original HiQA repository architecture and
pipeline logic while replacing all paid / API components with **free local tools only**.

---

## Architecture

```
mini_hiqa/
├── app_streamlit.py          ← Main Streamlit UI
├── knowledge_client.py       ← Multi-route retrieval core
├── app.py                    ← Pipeline orchestrator + LLM answer
├── requirements.txt
│
├── build_tool/
│   ├── pdf2md.py             ← Stage 1: PDF → Markdown
│   ├── md2csv.py             ← Stage 2: Markdown → hierarchical CSV
│   └── section2embedding.py  ← Stage 3: CSV → FAISS index
│
├── service/
│   ├── image_service.py      ← Image OCR stub (optional)
│   └── keyword_setting.py    ← NLP / keyword config
│
├── utils/
│   ├── filter.py             ← Stage 4: keyword enrichment
│   └── parser_utils.py       ← Shared text utilities
│
├── datasets/                 ← Intermediate files (output.md, output.csv …)
├── indexes/                  ← FAISS index + metadata.pkl
└── logs/
```

---

## Pipeline

```
PDF
 │
 ▼ build_tool/pdf2md.py
 │  PyMuPDF + pdfplumber + pytesseract OCR fallback
 │  Font-size heuristics → headings → clean Markdown + page markers
 │
 ▼ build_tool/md2csv.py
 │  Parse # / ## / ### headings → hierarchical CSV rows
 │  Fields: chunk_id, title, parent, level, page, type, path, text, keywords
 │
 ▼ utils/filter.py
 │  spaCy NER + YAKE keyphrase extraction
 │  Populates the "keywords" field in the CSV
 │
 ▼ build_tool/section2embedding.py
 │  Enriched text: "Title: … Parent: … Path: … Keywords: … Content: …"
 │  Embedded with BAAI/bge-small-en-v1.5  →  FAISS IndexFlatIP
 │  Saves: indexes/faiss.index, indexes/metadata.pkl
 │
 ▼ knowledge_client.py  (retrieval)
 │  Route A — Semantic   : FAISS cosine similarity
 │  Route B — BM25       : rank-bm25 keyword search
 │  Route C — Hierarchy  : title / path / parent token overlap + keywords
 │  Fusion: 0.5·A + 0.3·B + 0.2·C
 │  Rerank: BAAI/bge-reranker-base (CrossEncoder)
 │
 ▼ app.py  (LLM answer)
    Ollama local LLM (mistral / llama3 / phi3 …)
    Context-only prompt → grounded answer with page citations
```

---

## Installation

### 1. Python dependencies

```bash
pip install -r requirements.txt
```

### 2. spaCy language model

```bash
python -m spacy download en_core_web_sm
```

### 3. Ollama (local LLM)

```bash
# Install from https://ollama.com/download
ollama serve                 # start daemon
ollama pull mistral          # pull a model (or llama3, phi3, gemma2 …)
```

### 4. Tesseract OCR (optional, for scanned PDFs)

```bash
# Ubuntu / Debian
sudo apt-get install tesseract-ocr

# macOS
brew install tesseract
```

---

## Usage

### Streamlit UI (recommended)

```bash
streamlit run app_streamlit.py
```

Open http://localhost:8501, upload a PDF, and start chatting.

### Command-line interface

```bash
# Single question
python app.py path/to/document.pdf -q "What is the total revenue?"

# Interactive mode
python app.py path/to/document.pdf

# Force pipeline rebuild (ignores cached files)
python app.py path/to/document.pdf --rebuild
```

### Run individual pipeline stages

```bash
# Stage 1: PDF → Markdown
python build_tool/pdf2md.py document.pdf -o datasets/output.md

# Stage 2: Markdown → CSV
python build_tool/md2csv.py datasets/output.md -o datasets/output.csv

# Stage 3: Keyword enrichment
python utils/filter.py datasets/output.csv -o datasets/output_enriched.csv

# Stage 4: Embeddings + FAISS
python build_tool/section2embedding.py datasets/output_enriched.csv
```

---

## Key Design Decisions

| HiQA Concept | This Implementation |
|---|---|
| PDF extraction | PyMuPDF (font-size headings) + pdfplumber (tables) |
| Hierarchical chunking | Section-based, not fixed-size sliding window |
| Enriched embeddings | Title + Parent + Path + Keywords + Content |
| Embedding model | BAAI/bge-small-en-v1.5 (free, local) |
| Multi-route retrieval | Semantic (FAISS) + BM25 + Hierarchy |
| Reranker | BAAI/bge-reranker-base (CrossEncoder, free) |
| LLM | Ollama (local, zero cost) |
| No hallucination | System prompt enforces document-only answers |

---

## Intermediate Files

After processing, the following files are preserved for inspection:

| File | Description |
|------|-------------|
| `datasets/output.md` | Raw markdown from PDF |
| `datasets/output.csv` | Hierarchical chunks (no keywords) |
| `datasets/output_enriched.csv` | Chunks with keywords |
| `indexes/faiss.index` | FAISS vector index |
| `indexes/metadata.pkl` | Parallel metadata list |

---

## Embedding Model Alternatives

```python
# In section2embedding.py or app.py, change DEFAULT_MODEL to:
"BAAI/bge-small-en-v1.5"      # default – fast, accurate
"intfloat/e5-small-v2"         # fallback
"BAAI/bge-base-en-v1.5"       # more accurate, larger
"sentence-transformers/all-MiniLM-L6-v2"  # very fast
```

---

## Supported Ollama Models

Any model served by your local Ollama instance is supported:

```bash
ollama pull mistral
ollama pull llama3
ollama pull phi3
ollama pull gemma2
ollama pull qwen2
```

---

## Limitations

- Designed for **small to medium PDFs** (up to ~200 pages / ~50 MB).
- Scanned PDFs require Tesseract OCR (slower, less accurate).
- Complex multi-column layouts may lose some structure in pdf2md.
- First run downloads embedding + reranker models (~400 MB total).
