---
title: FastAPI Bilingual RAG Assistant
emoji: ⚡
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
license: mit
---

# ⚡ FastAPI Bilingual RAG System (Arabic RTL + Amiri & English LTR)

> **LLM4Yemen Program — Track B | Week 3 Capstone Project**  
> A production-ready, end-to-end **Retrieval-Augmented Generation (RAG)** application grounded in **20 authentic official FastAPI documentation files** (MIT License), featuring **Hybrid Search (ChromaDB + BM25 + Weighted RRF)**, **Multilingual Cross-Encoder Reranking**, **Google Gemini 3.5 Flash Lite** grounded generation with inline citations, **PBKDF2 Authentication**, and full **Arabic (RTL + Amiri font) / English (LTR)** UI switching.

---

## 🔗 Live Links & Key Deliverables

| Deliverable | Link / Location |
|---|---|
| **GitHub Repository** | https://github.com/Ibrahim-Alamah/RAG-Capstone-Project |
| **Live Demo (Railway)** | https://rag-capstone-project-production.up.railway.app |
| **Domain Specification** | [`domain.md`](domain.md) |
| **System Architecture** | [`architecture.md`](architecture.md) |
| **One-Page ADR** | [`ADR.md`](ADR.md) |
| **Retrieval Evaluation (`Recall@5` on 30 Golden Questions)** | [`evaluation/retrieval_report.md`](evaluation/retrieval_report.md) |
| **RAGAS Evaluation (20 Questions)** | [`evaluation/ragas_report.md`](evaluation/ragas_report.md) |
| **User & UI Testing Report** | [`evaluation/user_testing_report.md`](evaluation/user_testing_report.md) |
| **Cost Analysis (1K / 10K / 100K Users)** | [`cost_analysis.md`](cost_analysis.md) |

---

## 📊 Verified Evaluation Results (100% Real Measured Metrics)

### 1. Retrieval Evaluation — 30 Golden Questions (20 English + 10 Arabic)
| Retrieval Strategy | `Recall@5` (All 30) | `MRR@5` | English (20) | Arabic (10) |
|---|---:|---:|---:|---:|
| `bm25` (Sparse Lexical) | 1.0000 (30/30) | 0.9833 | 20/20 | 10/10 |
| `dense` (`intfloat/multilingual-e5-small`) | 1.0000 (30/30) | 0.9500 | 20/20 | 10/10 |
| `hybrid` (`0.65` Dense + `0.35` BM25 RRF) | 1.0000 (30/30) | 0.9500 | 20/20 | 10/10 |
| **`hybrid_rerank` (Production)** | **1.0000 (30/30)** | **0.9833** | **20/20** | **10/10** |

### 2. RAGAS End-to-End Evaluation — 20 Questions
Evaluated with **RAGAS** using `gemini-3.5-flash-lite` (`AnswerRelevancy strictness=1`) and `intfloat/multilingual-e5-small`:

| Metric | Score (0.0 – 1.0) | Valid / Total |
|---|---:|---:|
| **`Faithfulness`** | **0.9425** | 19/20 |
| **`Answer Relevancy`** | **0.9169** | 20/20 |
| **`Context Precision`** | **0.7841** | 20/20 |
| **`Context Recall`** | **0.6500** | 20/20 |

### 3. Cost Projections Summary (Railway + Gemini 3.5 Flash-Lite, Dec 2026)
| Monthly Active Users | Monthly Queries | Gemini API Cost | Railway Infra Cost | Total / Month | Cost / User |
|---|---:|---:|---:|---:|---:|
| **1,000 Users (Hobby)** | 10,000 | $12.65 | $8.01 | **$20.66** | $0.0207 |
| **10,000 Users (Pro)** | 100,000 | $126.50 | $40.40 | **$166.90** | $0.0167 |
| **100,000 Users (Pro Baseline)** | 1,000,000 | $1,265.00 | $242.50 | **$1,507.50** | $0.0151 |
| **100,000 Users (30% Redis Cache)** | 1,000,000 | $885.50 | $242.50 | **$1,128.00** | $0.0113 |

---

## 🏗️ Project Structure

```text
.
├── app.py                        # Main Gradio 5 Bilingual App (HF Spaces entry point)
├── requirements.txt              # Production dependencies
├── requirements-eval.txt         # Evaluation dependencies (RAGAS, datasets)
├── .env.example                  # Environment variables template
├── domain.md                     # Domain & 20-document corpus documentation
├── architecture.md               # System architecture & technical decisions
├── ADR.md                        # One-page Architecture Decision Record
├── cost_analysis.md              # 1K / 10K / 100K user cost analysis
├── data/
│   ├── raw/                      # 20 official FastAPI Markdown documents (MIT)
│   └── manifest.json             # Source URLs, word counts, and SHA-256 checksums
├── vector_store/                 # Persisted ChromaDB + BM25 index + ingestion stats
├── src/
│   ├── config.py                 # Centralized paths & hyperparameters
│   ├── ingest.py                 # Cleaning, section-aware chunking, E5 embeddings, ChromaDB
│   ├── retriever.py              # Hybrid Search (Dense + BM25 + RRF) + Cross-Encoder Reranking
│   ├── generator.py              # Gemini 3.5 Flash Lite grounded generation + citations
│   ├── auth.py                   # PBKDF2-HMAC-SHA256 authentication
│   └── i18n.py                   # Full Arabic (RTL + Amiri) & English (LTR) localization
├── scripts/
│   ├── download_docs.py          # Reproducible downloader for the 20 official FastAPI docs
│   ├── evaluate_retrieval.py     # Recall@5 & MRR@5 benchmark on 30 Golden Questions
│   ├── evaluate_ragas.py         # Real RAGAS evaluation on 20 questions
│   └── test_default_questions.py # 5-question bilingual smoke test
├── evaluation/                   # Golden datasets, raw JSON outputs & reports
└── screenshots/                  # Application screenshots
```

---

## 🚀 Quickstart (Run on Any Fresh Machine)

### 1. Clone the Repository
```bash
git clone https://github.com/Ibrahim-Alamah/RAG-Capstone-Project.git
cd RAG-Capstone-Project
```

### 2. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and add your Google Gemini API key (free key available from [Google AI Studio](https://aistudio.google.com/apikey)):
```bash
cp .env.example .env
```
Edit `.env`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

### 4. (Optional) Re-download Documents & Rebuild Vector Store
The 20 official documents and pre-built `vector_store/` are already included, or you can reproduce everything from scratch:
```bash
python scripts/download_docs.py
python -m src.ingest
```

### 5. Launch the Bilingual Gradio App
```bash
python app.py
```
Open `http://127.0.0.1:7860` in your browser.

### Authentication & Test Accounts
- Authentication uses salted **PBKDF2-HMAC-SHA256** (100,000 iterations) with pre-computed password hashes in `src/auth.py` (no plaintext passwords are stored in the repository).
- Four accounts are provisioned (`demo`, `tester1`, `tester2`, `tester3`), and passwords can also be overridden at runtime via environment variables (`DEMO_PASSWORD`, `TESTER1_PASSWORD`, `TESTER2_PASSWORD`, `TESTER3_PASSWORD`).
- Reviewer/tester credentials are shared privately outside the public repository.

---

## 🧪 Reproducing Evaluations

### Retrieval Evaluation (`Recall@5` on 30 Golden Questions)
```bash
python scripts/evaluate_retrieval.py
```

### Default 5-Question Bilingual Verification
```bash
python scripts/test_default_questions.py
```

### RAGAS Evaluation (20 Questions)
```bash
pip install -r requirements-eval.txt
python scripts/evaluate_ragas.py
```

---

## ☁️ Deploying to Railway (Recommended) or Hugging Face Spaces

### Option A: Deploy on Railway (Direct from GitHub)
This repository includes a production [`Dockerfile`](Dockerfile) (CPU-only PyTorch for fast, lightweight builds) and [`railway.json`](railway.json).
1. Sign in to [Railway](https://railway.com) with your GitHub account.
2. Click **New Project → Deploy from GitHub repo** and select **`Ibrahim-Alamah/RAG-Capstone-Project`**.
3. Open **Variables** and add:
   - `GEMINI_API_KEY` = your Google Gemini API key
   - `GEMINI_MODEL` = `gemini-3.5-flash-lite`
4. Open **Settings → Networking → Generate Domain** to get your public **Live Demo URL**.

### Option B: Deploy on Hugging Face Spaces
This repository also includes the required YAML Space metadata header at the top of `README.md` (`sdk: gradio`, `sdk_version: 5.50.0`, `app_file: app.py`).
1. Create a new **Gradio Space** on [Hugging Face Spaces](https://huggingface.co/spaces).
2. Push this repository to the Space remote.
3. In **Space Settings → Variables and secrets**, add `GEMINI_API_KEY` and `GEMINI_MODEL=gemini-3.5-flash-lite`.

---

## 🖼️ Screenshots

### 1. Arabic Login Screen (RTL + Amiri Font)
![Arabic Login Screen](screenshots/01_login_ar_rtl.png)

### 2. Arabic Grounded Q&A with Citations (RTL + Amiri Font)
![Arabic Q&A](screenshots/02_qa_ar_rtl.png)

### 3. English Grounded Q&A with Citations (LTR + Inter Font)
![English Q&A](screenshots/03_qa_en_ltr.png)
