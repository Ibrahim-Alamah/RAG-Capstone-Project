# Cost Analysis — FastAPI Bilingual RAG System

This document provides a transparent, unit-economics cost analysis for operating and scaling the **FastAPI Bilingual RAG System** across **1,000**, **10,000**, and **100,000 Monthly Active Users (MAU)**.

---

## 1. Pricing Basis & Explicit Assumptions

### Verified Unit Pricing
| Component | Provider / Model | Verified Unit Price |
|---|---|---|
| **LLM Generation (Input)** | Google Gemini 2.5 Flash API | **$0.30 / 1M input tokens** |
| **LLM Generation (Output)** | Google Gemini 2.5 Flash API | **$2.50 / 1M output tokens** |
| **Dense Embeddings** | `intfloat/multilingual-e5-small` (self-hosted) | **$0.00 / token** (runs locally on app compute) |
| **Cross-Encoder Reranker** | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (self-hosted) | **$0.00 / query** (runs locally on app compute) |
| **Vector Store (Small–Medium)** | ChromaDB PersistentClient (embedded) | **$0.00 / month** (on local disk) |
| **Hosting — Entry Tier** | Hugging Face Spaces — CPU Basic (2 vCPU, 16 GB RAM) | **$0.00 / month** (Free tier) |
| **Hosting — Production CPU** | Hugging Face Spaces — CPU Upgrade (8 vCPU, 32 GB RAM) | **$0.03 / hour** (`$21.90 / month` for 730 hrs) |

### Usage & Token Assumptions
- **Queries per MAU:** `10 queries / user / month` (typical developer documentation assistant usage).
- **Input Tokens per Query:** `1,300 tokens`
  - System instruction + bilingual grounding rules + user question: `~200 tokens`
  - Top-5 retrieved chunks (`~900 chars` / `~220 tokens` each): `~1,100 tokens`
- **Output Tokens per Query:** `350 tokens` (concise, source-cited technical explanation).
- **LLM API Cost per Query:**
  - Input: `(1,300 / 1,000,000) × $0.30 = $0.000390`
  - Output: `(350 / 1,000,000) × $2.50 = $0.000875`
  - **Total LLM Cost per Query:** **`$0.001265`**

---

## 2. Monthly Cost Breakdown Across Three Scenarios

### Scenario A: 1,000 Monthly Active Users (10,000 queries / month)
- **Traffic Profile:** ~333 queries/day (~0.23 queries/minute average).
- **Token Volume:**
  - Input: `10,000 × 1,300 = 13,000,000` tokens (13M) → `13 × $0.30 = $3.90`
  - Output: `10,000 × 350 = 3,500,000` tokens (3.5M) → `3.5 × $2.50 = $8.75`
- **Infrastructure:** Single Hugging Face Space on **CPU Basic (Free)** with embedded ChromaDB and local E5 + Cross-Encoder models.

| Cost Category | Calculation | Monthly Cost (USD) |
|---|---|---:|
| Gemini API — Input Tokens | `13M × $0.30` | $3.90 |
| Gemini API — Output Tokens | `3.5M × $2.50` | $8.75 |
| Embeddings & Reranker API | Self-hosted in-process | $0.00 |
| Vector Database (ChromaDB) | Embedded on local disk | $0.00 |
| Application Hosting | HF Spaces CPU Basic (2 vCPU / 16 GB) | $0.00 |
| **Total Monthly Cost** | | **$12.65** |
| **Cost per User / Month** | `$12.65 / 1,000` | **$0.0127** |

---

### Scenario B: 10,000 Monthly Active Users (100,000 queries / month)
- **Traffic Profile:** ~3,333 queries/day (~2.3 queries/minute average; ~15–20 QPM peak).
- **Token Volume:**
  - Input: `100,000 × 1,300 = 130,000,000` tokens (130M) → `130 × $0.30 = $39.00`
  - Output: `100,000 × 350 = 35,000,000` tokens (35M) → `35 × $2.50 = $87.50`
- **Infrastructure:** Upgrade to **HF Spaces CPU Upgrade (8 vCPU, 32 GB RAM)** (`$0.03/hr × 730 hrs = $21.90/mo`) to handle concurrent Cross-Encoder reranking without queueing latency.

| Cost Category | Calculation | Monthly Cost (USD) |
|---|---|---:|
| Gemini API — Input Tokens | `130M × $0.30` | $39.00 |
| Gemini API — Output Tokens | `35M × $2.50` | $87.50 |
| Embeddings & Reranker API | Self-hosted on 8 vCPU | $0.00 |
| Vector Database (ChromaDB) | Embedded persistent volume | $0.00 |
| Application Hosting | HF Spaces CPU Upgrade (`$0.03/hr × 730h`) | $21.90 |
| **Total Monthly Cost** | | **$148.40** |
| **Cost per User / Month** | `$148.40 / 10,000` | **$0.0148** |

---

### Scenario C: 100,000 Monthly Active Users (1,000,000 queries / month)
- **Traffic Profile:** ~33,333 queries/day (~23.1 queries/minute average; ~100+ QPM peak).
- **Token Volume:**
  - Input: `1,000,000 × 1,300 = 1,300,000,000` tokens (1,300M) → `1,300 × $0.30 = $390.00`
  - Output: `1,000,000 × 350 = 350,000,000` tokens (350M) → `350 × $2.50 = $875.00`
- **Infrastructure:** Horizontally scaled stateless app replicas (**4× 8-vCPU / 32 GB nodes** = `$87.60/mo`) backed by a shared managed Vector DB + Redis semantic cache + observability (`$95.00/mo`).

| Cost Category | Calculation | Monthly Cost (USD) |
|---|---|---:|
| Gemini API — Input Tokens | `1,300M × $0.30` | $390.00 |
| Gemini API — Output Tokens | `350M × $2.50` | $875.00 |
| Embeddings & Reranker API | Self-hosted across 4 replicas | $0.00 |
| Shared Vector DB + Redis Cache + Logs | Managed infrastructure tier | $95.00 |
| Application Hosting | `4 × $21.90` (32 vCPU total) | $87.60 |
| **Total Monthly Cost (Unoptimized)** | | **$1,447.60** |
| **Cost per User / Month** | `$1,447.60 / 100,000` | **$0.0145** |

---

## 3. Summary Comparison Table

| Scenario | Monthly Queries | LLM API Cost | Compute & Infra | Total / Month | Cost / User |
|---|---:|---:|---:|---:|---:|
| **1,000 Users** | 10,000 | $12.65 | $0.00 | **$12.65** | $0.0127 |
| **10,000 Users** | 100,000 | $126.50 | $21.90 | **$148.40** | $0.0148 |
| **100,000 Users (Baseline)** | 1,000,000 | $1,265.00 | $182.60 | **$1,447.60** | $0.0145 |
| **100,000 Users (With 30% Cache)** | 1,000,000 | $885.50 | $182.60 | **$1,068.10** | $0.0107 |

---

## 4. Key Cost Drivers & Optimization Levers
1. **Output Tokens Dominate LLM Spend (~69% of API cost):** Because Gemini Flash output tokens (`$2.50/1M`) cost ~8.3× more than input tokens (`$0.30/1M`), keeping answers concise and structured directly protects margins.
2. **Self-Hosted Embeddings & Reranking Save Thousands at Scale:** Running `multilingual-e5-small` and `mmarco-mMiniLMv2` locally eliminates per-call embedding and commercial reranker API fees (e.g., Cohere Rerank at `$2.00 / 1,000 searches` would add `$2,000/month` at 1M queries).
3. **Semantic Caching (Redis):** Because technical documentation queries repeat frequently (e.g., CORS, JWT, `Depends`), a conservative 30% semantic cache hit rate reduces Scenario C monthly spend from **$1,447.60** to **$1,068.10** (`-26.2%`).
4. **Prompt / Context Compression:** Tightening `top_k` from 5 to 3 on high-confidence reranker hits (`score > 5.0`) trims input tokens by ~35% without hurting faithfulness.
