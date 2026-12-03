# Architecture Decision Record (ADR) — FastAPI Bilingual RAG System

**Status:** Accepted | **Date:** December 2026 | **Program:** LLM4Yemen — Track B (Week 3 Capstone)

---

## 1. Context & Problem Statement
We built a reproducible, publicly deployed, bilingual (**Arabic RTL + Amiri / English LTR**) Retrieval-Augmented Generation (RAG) system grounded in **20 authentic official FastAPI documentation files** (31,336 words, MIT License). The architecture must deliver accurate, source-cited answers in Arabic and English, run reliably inside constrained Docker containers on **Railway**, protect access with authentication, and scale predictably from 1,000 to 100,000 monthly active users.

---

## 2. Key Architectural Decisions & Rationale

| # | Decision Area | Chosen Solution | Alternatives Considered | Rationale & Trade-offs |
|---|---|---|---|---|
| **ADR-1** | **Knowledge Corpus & Cleaning** | 20 official FastAPI Markdown docs (`fastapi/fastapi`, MIT) with MkDocs/HTML cleaning and LF-normalized SHA-256 tracking | Scraped blog posts, PDF manuals | Official docs guarantee factual accuracy, clean headings, and MIT licensing. Cleaning MkDocs tags (`{* ... *}`, `<div class="termy">`) removes markup noise; LF-normalized hashing ensures cross-OS (Windows/Linux) consistency. |
| **ADR-2** | **Chunking & Incremental Ingestion** | Section-aware Markdown heading split + recursive overlap (`900` chars, `150` overlap) + `Document \| Section` header injection (**389 chunks**, avg 603.5 chars) with incremental SHA-256 skip/update and per-file error isolation | Fixed-size splitting, full DB wipe on every run | Preserves technical hierarchy and fits inside 512-token model windows. Incremental ingestion skips unchanged files, replaces chunks only for modified docs (no duplicates), and isolates unreadable files. |
| **ADR-3** | **Embedding Model** | `intfloat/multilingual-e5-small` (384d, self-hosted, `"passage:"`/`"query:"` prefixes, pre-cached in Docker) | OpenAI `text-embedding-3-small`, `BAAI/bge-m3` | Native Arabic + English cross-lingual alignment, ~470 MB footprint, fast CPU inference, and **$0 external API cost**. Larger models like `bge-m3` (~2.2 GB) exceed entry Railway RAM budgets. |
| **ADR-4** | **Vector Database** | ChromaDB (`PersistentClient`, cosine HNSW) + persisted JSON BM25 corpus committed and baked into Docker image | Pinecone, Qdrant Cloud, FAISS | Zero external server setup, native metadata storage (`doc_id`, `section_heading`, `source_web_url`), and full data persistence across Railway container restarts and redeployments without ephemeral data loss. |
| **ADR-5** | **Hybrid Retrieval & Reranking** | Hybrid Search (`0.65` Dense + `0.35` BM25 via RRF `k=60`) + Cross-Encoder Reranking (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) | Dense-only, BM25-only, Cohere Rerank API | Combines Arabic semantic recall with exact English API identifier matching (`APIRouter`, `SQLModel`, `CORSMiddleware`). Verified on 30 Golden Questions: **`Recall@5 = 1.0000` (30/30)** and **`MRR@5 = 0.9833`**. |
| **ADR-6** | **Generation LLM** | Google Gemini 3.5 Flash-Lite (`google-genai`, `temperature=0.1`, 30s timeout, bounded exponential-backoff retry for `429`/`503`) | OpenAI GPT-4o, local 7B/8B LLM | High Arabic/English fluency, strict grounding/abstention, economical pricing (`$0.30/1M` input, `$2.50/1M` output → `$0.001265/query`), and resilient error handling without leaking API keys. |
| **ADR-7** | **UI, i18n & Auth** | Gradio 5 (`gr.Blocks`) with dynamic JS/CSS RTL (`Amiri` font) ↔ LTR (`Inter` font) toggle + PBKDF2-HMAC-SHA256 login | Streamlit, Gradio built-in English-only auth | Custom Gradio authentication enables complete Arabic RTL + Amiri localization across *all* screens (including login), while `dir="ltr"` isolation keeps English code and source snippets crisp. |
| **ADR-8** | **Deployment & Runtime Memory** | **Railway** via custom CPU-PyTorch `Dockerfile` + `railway.json` (`healthcheckPath: /`), pre-cached HF models (`HF_HUB_OFFLINE=1`), Railway Secrets (`GEMINI_API_KEY`), and `LOW_MEMORY_MODE=1` | Uncached runtime download, paid GPU VMs | Pre-caching models in Docker eliminates cold-start `502` download timeouts; `LOW_MEMORY_MODE=1` loads embedder and reranker sequentially with `gc.collect()` to stay safely within Railway container RAM limits (`$20.66/mo` at 1K MAU → `$166.90/mo` at 10K MAU). |

---

## 3. Consequences & Scaling Path
- **Docker Image Size vs. Cold-Start Reliability:** Pre-caching ~940 MB of model weights increases Docker image size, but eliminates runtime Hugging Face Hub network failures and guarantees fast, deterministic first-query responses on Railway.
- **Horizontal Scaling (100K MAU):** Embedded read-only ChromaDB works cleanly for 1K–10K MAU; at 100K MAU, scaling across multiple Railway replicas pairs with a shared Vector DB service + Redis semantic cache (modeled in `cost_analysis.md`).
