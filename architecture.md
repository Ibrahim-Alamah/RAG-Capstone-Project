# System Architecture — FastAPI Bilingual RAG System

## 1. High-Level Architecture Overview

```mermaid
flowchart LR
    A["20 Official FastAPI Docs<br/>(Markdown, MIT License)"] --> B["Ingestion Pipeline<br/>(Clean MkDocs + Section-Aware Chunking)"]
    B --> C["389 Contextualized Chunks<br/>(Avg 603.5 chars)"]
    C --> D["Dense Embeddings<br/>intfloat/multilingual-e5-small (384d)"]
    C --> E["Lexical Index<br/>BM25Okapi Corpus"]
    D --> F["ChromaDB PersistentClient<br/>(Cosine HNSW)"]

    U["User Query (AR RTL / EN LTR)<br/>Gradio UI + PBKDF2 Auth"] --> Q1["Dense Search (Top-15)"]
    U --> Q2["BM25 Lexical Search (Top-15)"]
    F --> Q1
    E --> Q2
    Q1 --> RRF["Weighted Reciprocal Rank Fusion<br/>(0.65 Dense + 0.35 BM25, k=60)"]
    Q2 --> RRF
    RRF --> RR["Cross-Encoder Reranker<br/>mmarco-mMiniLMv2-L12-H384-v1"]
    RR --> TOP5["Top-5 Grounded Contexts"]
    TOP5 --> LLM["Google Gemini 3.5 Flash Lite<br/>(Strict Grounding + Citations)"]
    LLM --> OUT["Bilingual Cited Answer + Official Links"]
```

---

## 2. Ingestion Pipeline & Technical Decisions

### 2.1 Document Cleaning (`src/ingest.py`)
Official FastAPI Markdown files contain MkDocs-specific directives (`{* ../../docs_src/... *}`, `{ #anchor }`, `/// tip`, `<div class="termy">`, inline `<font>`/`<span>` HTML tags). Cleaning these artifacts before chunking removes non-semantic markup noise while preserving headings, prose, parameter names, and code snippets.

### 2.2 Chunking Strategy: Section-Aware Markdown + Overlapping Recursive Splitting
- **Configuration:** `chunk_size = 900` characters, `chunk_overlap = 150` characters, `min_chunk_chars = 80`.
- **Actual Corpus Yield:** **389 chunks** across 20 documents, averaging **603.5 characters/chunk**.
- **Contextual Header Injection:** Every chunk is prefixed with `Document: <Title> | Section: <Heading Hierarchy>` before embedding and BM25 indexing.
- **Rationale:**
  1. Technical documentation is naturally organized by hierarchical Markdown headings (`#`, `##`, `###`). Splitting along section boundaries prevents mixing unrelated subtopics (e.g., `allow_credentials` vs. `allow_methods` in CORS).
  2. Recursive splitting at paragraph/sentence boundaries with 150-character overlap preserves cross-sentence continuity without exceeding the 512-token input limit of `multilingual-e5-small` and the Cross-Encoder.
  3. Injecting the document title and section breadcrumb into each chunk prevents "orphaned chunks" that lose context when retrieved independently.

### 2.3 Embedding Model: `intfloat/multilingual-e5-small`
- **Dimension:** 384 (L2-normalized for cosine similarity).
- **Prefix Protocol:** Uses the model's required asymmetric prefixes (`"passage: "` at indexing time and `"query: "` at search time).
- **Rationale:**
  1. **True Arabic + English Cross-Lingual Alignment:** Trained on 100 languages including Arabic and English, allowing Arabic user queries to accurately retrieve English FastAPI documentation passages.
  2. **CPU Efficiency on Hugging Face Spaces:** At ~470 MB and 384 dimensions, it embeds the entire 389-chunk corpus in ~36 seconds on CPU and encodes user queries in <40 ms without requiring paid GPU hardware.
  3. **Zero External API Cost:** Eliminates recurring embedding API bills and latency.

### 2.4 Vector Database: ChromaDB (`PersistentClient`, Cosine HNSW)
- **Collection:** `fastapi_docs_v1` stored persistently under `vector_store/chroma_db/`.
- **Metadata Stored per Chunk:** `doc_id`, `title`, `category`, `section_heading`, `source_web_url`, `chunk_index`.
- **Rationale:**
  1. **Zero-Infrastructure Portability:** Runs embedded in Python with zero external server processes, making it ideal for Hugging Face Spaces and single-command reproduction on any fresh machine.
  2. **Rich Metadata Filtering & Persistence:** Stores embeddings, document text, and official source URLs together on disk so the application starts immediately without re-indexing.

---

## 3. Hybrid Retrieval & Cross-Encoder Reranking (`src/retriever.py`)

### 3.1 Hybrid Search (Dense + BM25 + Weighted RRF)
- **Dense Search:** Retrieves Top-15 semantic candidates from ChromaDB using `multilingual-e5-small`.
- **Sparse Lexical Search:** Retrieves Top-15 keyword matches using `BM25Okapi` over a Unicode-aware regex tokenizer (`[a-z0-9_]+|[\u0600-\u06FF]+`).
- **Fusion Formula (Weighted Reciprocal Rank Fusion):**
  $$\text{RRF}(d) = 0.65 \cdot \frac{1}{60 + \text{rank}_{\text{dense}}(d)} + 0.35 \cdot \frac{1}{60 + \text{rank}_{\text{bm25}}(d)}$$
- **Why Weighted (`0.65` Dense / `0.35` BM25):** English technical queries benefit strongly from BM25 matching exact API identifiers (`CORSMiddleware`, `OAuth2PasswordBearer`, `SQLModel`, `APIRouter`), while Arabic cross-lingual queries rely primarily on multilingual dense embeddings. Weighting dense slightly higher protects Arabic recall while preserving exact-identifier lexical precision.

### 3.2 Cross-Encoder Reranking
- **Model:** `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (multilingual Cross-Encoder trained on mMARCO across 14 languages including Arabic and English).
- **Stage:** Takes the Top-15 candidates from Hybrid RRF, jointly encodes each `(query, passage)` pair, and selects the **Top-5** highest-scoring passages for LLM generation.
- **Benefit:** Unlike bi-encoders (which encode query and passage separately), Cross-Encoders compute full token-level cross-attention between the query and passage, substantially improving top-rank precision (`MRR@5`) and downstream RAGAS Context Precision.

---

## 4. Grounded Generation, UI & Authentication

### 4.1 LLM Generation (`src/generator.py`)
- **Model:** Google Gemini 3.5 Flash Lite (`google-genai` SDK, `temperature = 0.1`).
- **Grounding Policy:** System instructions enforce strict context-only answering, explicit abstention when context is insufficient, inline `[Source N]` citations, and response language matching (Arabic or English).

### 4.2 Bilingual Gradio UI & Authentication (`app.py`, `src/i18n.py`, `src/auth.py`)
- **UI Framework:** Gradio 5 (`gr.Blocks`) configured for Hugging Face Spaces.
- **Full Bilingual Dynamic Switching:** Toggling between `العربية` and `English` dynamically updates `document.documentElement.dir` (`rtl` / `ltr`), applies Google Fonts **Amiri** for Arabic and **Inter** for English, translates every label/button/heading/example/login form, and switches the LLM output language.
- **Authentication:** Salted `PBKDF2-HMAC-SHA256` (100,000 iterations) with constant-time comparison (`hmac.compare_digest`) supporting a public `demo` account and 3 dedicated test user accounts (`tester1`, `tester2`, `tester3`).
