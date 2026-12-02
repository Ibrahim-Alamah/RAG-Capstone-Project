# Architecture Decision Record (ADR) — FastAPI Bilingual RAG System

**Status:** Accepted | **Date:** 2026 | **Program:** LLM4Yemen — Track B (Week 3 Capstone)

---

## 1. Context & Problem Statement
We need a reproducible, publicly deployed, bilingual (**Arabic RTL + Amiri / English LTR**) Retrieval-Augmented Generation (RAG) system grounded in **20 authentic official FastAPI documentation files** (31,336 words, MIT License). The system must run reliably on free/low-cost CPU infrastructure (Hugging Face Spaces), support authenticated user access, cite official documentation sources accurately, and maintain predictable unit economics up to 100,000 monthly active users.

---

## 2. Key Architectural Decisions & Rationale

| # | Decision Area | Chosen Solution | Alternatives Considered | Rationale & Trade-offs |
|---|---|---|---|---|
| **ADR-1** | **Knowledge Corpus & Cleaning** | 20 official FastAPI Markdown docs (`fastapi/fastapi`, MIT) with MkDocs/HTML stripping | Scraped blog posts, PDF manuals | Official docs guarantee 100% factual accuracy, structured headings, and clean licensing. Stripping MkDocs tags (`{* ... *}`, `<div class="termy">`) removes markup noise before indexing. |
| **ADR-2** | **Chunking Strategy** | Section-aware Markdown heading split + recursive overlap (`900` chars, `150` overlap) + `Document \| Section` header injection (**389 chunks**, avg 603.5 chars) | Fixed-size character chunking, sentence-only splitting | Preserves technical hierarchy and prevents orphaned chunks. Fits comfortably within the 512-token limit of both the embedding model and Cross-Encoder. |
| **ADR-3** | **Embedding Model** | `intfloat/multilingual-e5-small` (384d, self-hosted, `"passage:"`/`"query:"` prefixes) | OpenAI `text-embedding-3-small`, `BAAI/bge-m3` | Native Arabic + English cross-lingual alignment, ~470 MB footprint, fast CPU inference (<40 ms/query), and **$0 external API cost**. Larger models like `bge-m3` (~2.2 GB) are slower on free CPU Spaces. |
| **ADR-4** | **Vector Database** | ChromaDB (`PersistentClient`, cosine HNSW) + persisted JSON BM25 corpus | Pinecone, Qdrant Cloud, FAISS | Zero external server setup, native metadata storage (`doc_id`, `section_heading`, `source_web_url`), and instant persistence on Hugging Face Spaces and fresh developer machines. |
| **ADR-5** | **Retrieval & Reranking** | Hybrid Search (`0.65` Dense + `0.35` BM25 via RRF `k=60`) + Cross-Encoder Reranking (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) | Dense-only, BM25-only, Cohere Rerank API | Combines Arabic semantic recall with exact English API identifier matching (`APIRouter`, `SQLModel`, `CORSMiddleware`). Verified on 30 Golden Questions: **`Recall@5 = 1.0000` (30/30)** and **`MRR@5 = 0.9833`** (+0.0333 MRR over Dense/Hybrid alone), with $0 reranker API cost. |
| **ADR-6** | **Generation LLM** | Google Gemini 3.5 Flash Lite (`google-genai`, `temperature=0.1`, strict citation prompt) | OpenAI GPT-4o, local 7B/8B LLM | High bilingual Arabic/English fluency, strong grounding adherence, low latency, and economical Flash-tier pricing (`$0.30/1M` input, `$2.50/1M` output → `$0.001265/query` conservative Flash-tier budget). |
| **ADR-7** | **UI, i18n & Auth** | Gradio 5 (`gr.Blocks`) with dynamic JS/CSS RTL (`Amiri` font) ↔ LTR (`Inter` font) toggle + PBKDF2-HMAC-SHA256 login | Streamlit, Gradio built-in English-only `auth` | Custom Gradio login view enables full Arabic RTL + Amiri localization across *all* screens (including authentication), while keeping HF Spaces deployment native and simple. |
| **ADR-8** | **Deployment Platform** | Hugging Face Spaces (Gradio SDK, CPU Basic Free tier for demo; CPU Upgrade at 10K+ MAU) | Railway, AWS ECS | Zero-cost public Live Demo URL, native Gradio support, built-in Secrets management for `GEMINI_API_KEY`, and seamless scaling path (`$12.65/mo` at 1K MAU → `$148.40/mo` at 10K MAU → `$1,068–$1,448/mo` at 100K MAU). |

---

## 3. Verified Quality & Consequences Accepted
- **Measured Retrieval & RAGAS Benchmarks:** 30 Golden Questions achieved **`Recall@5 = 1.0000`** and **`MRR@5 = 0.9833`**; 20-question RAGAS evaluation achieved **`Faithfulness = 0.9400`**, **`Answer Relevancy = 0.9687`**, **`Context Precision = 0.7841`**, and **`Context Recall = 0.7000`**; 5/5 bilingual default test questions passed with grounded citations.
- **Cold Start on Fresh Environments:** First startup without cached Hugging Face weights downloads ~940 MB total (`e5-small` + `mmarco-mMiniLMv2`); mitigated by HF Spaces container caching and committing the lightweight `vector_store/` index.
- **Horizontal Scaling Beyond 10K MAU:** Embedded ChromaDB works cleanly on a single node up to ~10K MAU; scaling to 100K MAU requires migrating the vector store to a shared managed instance (Qdrant/Chroma server) plus Redis semantic caching (accounted for in `cost_analysis.md`).
- **API Key Dependency:** Generation depends on `GEMINI_API_KEY`; the app handles missing/invalid keys gracefully with localized error feedback rather than crashing.
