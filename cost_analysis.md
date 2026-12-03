# Cost Analysis — FastAPI Bilingual RAG System (Railway + Gemini 3.5 Flash-Lite)

This document provides a reproducible, unit-economics cost analysis for operating and scaling the **FastAPI Bilingual RAG System** on **Railway** with **Google Gemini 3.5 Flash-Lite** across **1,000**, **10,000**, and **100,000 Monthly Active Users (MAU)**.

---

## 1. Verified Official Pricing & Reference Date
**Pricing Verification Date:** December 2026  
**Sources:**
- **Google Gemini API Pricing:** Google AI Studio / Vertex AI official documentation (`https://ai.google.dev/pricing`)
- **Railway Official Pricing:** Railway pricing documentation (`https://railway.com/pricing`)

| Component | Provider / Model (Actual Production Stack) | Verified Official Rate | Billing Type |
|---|---|---|---|
| **LLM Generation — Input** | Google `gemini-3.5-flash-lite` | **$0.30 / 1M input tokens** | Metered API |
| **LLM Generation — Output** | Google `gemini-3.5-flash-lite` | **$2.50 / 1M output tokens** | Metered API |
| **Dense Embeddings** | `intfloat/multilingual-e5-small` (self-hosted in Docker) | **$0.00 / token** | Included in Railway compute |
| **Cross-Encoder Reranker** | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (self-hosted in Docker) | **$0.00 / query** | Included in Railway compute |
| **Vector Database** | ChromaDB PersistentClient (embedded / Railway service) | **$0.00 license** | Included in Railway compute/storage |
| **Railway — Hobby Plan** | Base subscription (includes `$5.00` monthly usage credit) | **$5.00 / month** | Base + metered overage |
| **Railway — Pro Plan** | Base subscription (includes `$20.00` monthly usage credit) | **$20.00 / month** | Base + metered overage |
| **Railway — Compute CPU** | Metered active vCPU usage | **$20.00 / vCPU / month** | Metered per-second |
| **Railway — Compute RAM** | Metered active memory usage | **$10.00 / GB / month** | Metered per-second |
| **Railway — Volume Storage** | Persistent disk storage | **$0.15 / GB / month** | Metered |
| **Railway — Network Egress** | Outbound internet bandwidth | **$0.05 / GB** | Metered |

---

## 2. Explicit Usage & Token Assumptions (Estimated)
All numbers below distinguish **verified unit rates** (table above) from **estimated workload assumptions**:
- **Queries per MAU:** `10 queries / user / month` (standard developer documentation assistant engagement).
- **Input Tokens per Query:** `1,300 tokens`
  - System grounding prompt + bilingual rules + user question: `~200 tokens`
  - Top-5 retrieved chunks (`~603.5 chars` avg from `ingestion_stats.json` up to `900 chars` max → `~220 tokens × 5`): `~1,100 tokens`
- **Output Tokens per Query:** `350 tokens` (concise technical explanation with `[Source N]` citations).
- **Average Network Egress per Query:** `~20 KB` (Gradio JSON payload + rendered Markdown sources).
- **Unit LLM Cost per Query:**
  - Input: `(1,300 / 1,000,000) × $0.30 = $0.000390`
  - Output: `(350 / 1,000,000) × $2.50 = $0.000875`
  - **Total LLM Cost per Query:** **`$0.001265`**
- **Embedding & Reranker External API Cost:** **`$0.000000 / query`** (both models are pre-cached in Docker and run locally on Railway CPU).

---

## 3. Monthly Cost Breakdown Across Three Scenarios

### Scenario A: 1,000 Monthly Active Users (10,000 queries / month)
- **Traffic:** ~333 queries/day (~0.23 queries/minute average).
- **Railway Deployment Profile:** **Hobby Plan** (`$5/mo` includes `$5` credit), single container with `LOW_MEMORY_MODE=1` and embedded ChromaDB inside the Docker image.
  - Avg active CPU: `0.15 vCPU` → `0.15 × $20.00 = $3.00`
  - Avg active RAM: `0.50 GB` → `0.50 × $10.00 = $5.00`
  - Network Egress: `10,000 × 20 KB ≈ 0.20 GB` → `0.20 × $0.05 = $0.01`
  - Railway metered total = `$8.01` (`$5.00` included credit + `$3.01` overage = **`$8.01`**).

| Cost Category | Calculation | Monthly Cost (USD) |
|---|---|---:|
| Gemini `3.5-flash-lite` — Input | `13,000,000 tokens × ($0.30 / 1M)` | $3.90 |
| Gemini `3.5-flash-lite` — Output | `3,500,000 tokens × ($2.50 / 1M)` | $8.75 |
| Embeddings & Reranker API | Self-hosted in Docker | $0.00 |
| Railway Compute (CPU + RAM) | `(0.15 × $20) + (0.50 × $10)` | $8.00 |
| Railway Network Egress | `0.20 GB × $0.05` | $0.01 |
| **Estimated Total Monthly Cost** | `$12.65 + $8.01` | **$20.66** |
| **Estimated Cost per User / Month** | `$20.66 / 1,000` | **$0.0207** |
| **Estimated Cost per Query (All-In)** | `$20.66 / 10,000` | **$0.00207** |

---

### Scenario B: 10,000 Monthly Active Users (100,000 queries / month)
- **Traffic:** ~3,333 queries/day (~2.3 queries/minute average; ~15–20 QPM peak).
- **Railway Deployment Profile:** **Pro Plan** (`$20/mo` includes `$20` credit), single larger container with `LOW_MEMORY_MODE=0` (keeping `multilingual-e5-small` and `mmarco-mMiniLMv2` warm in RAM for low latency) + 2 GB persistent Volume.
  - Avg active CPU: `1.00 vCPU` → `1.00 × $20.00 = $20.00`
  - Active RAM (models warm): `2.00 GB` → `2.00 × $10.00 = $20.00`
  - Volume Storage: `2.00 GB` → `2.00 × $0.15 = $0.30`
  - Network Egress: `100,000 × 20 KB ≈ 2.00 GB` → `2.00 × $0.05 = $0.10`
  - Railway metered total = `$40.40` (`$20.00` included credit + `$20.40` overage = **`$40.40`**).

| Cost Category | Calculation | Monthly Cost (USD) |
|---|---|---:|
| Gemini `3.5-flash-lite` — Input | `130,000,000 tokens × ($0.30 / 1M)` | $39.00 |
| Gemini `3.5-flash-lite` — Output | `35,000,000 tokens × ($2.50 / 1M)` | $87.50 |
| Embeddings & Reranker API | Self-hosted warm in RAM | $0.00 |
| Railway Compute (CPU + RAM) | `(1.00 × $20) + (2.00 × $10)` | $40.00 |
| Railway Volume + Egress | `(2 GB × $0.15) + (2 GB × $0.05)` | $0.40 |
| **Estimated Total Monthly Cost** | `$126.50 + $40.40` | **$166.90** |
| **Estimated Cost per User / Month** | `$166.90 / 10,000` | **$0.0167** |
| **Estimated Cost per Query (All-In)** | `$166.90 / 100,000` | **$0.00167** |

---

### Scenario C: 100,000 Monthly Active Users (1,000,000 queries / month)
- **Traffic:** ~33,333 queries/day (~23.1 queries/minute average; ~100+ QPM peak).
- **Railway Deployment Profile:** **Pro Plan** with **4 horizontal app replicas** (`1.5 vCPU` + `2.0 GB RAM` each, `LOW_MEMORY_MODE=0`) + **dedicated Railway Vector DB & Redis Cache services** (`1.0 vCPU` + `2.0 GB RAM` + `10 GB` Volume).
  - App Replicas CPU: `4 × 1.5 vCPU = 6.0 vCPU × $20.00 = $120.00`
  - App Replicas RAM: `4 × 2.0 GB = 8.0 GB × $10.00 = $80.00`
  - Shared Vector DB + Redis Compute & Storage: `(1.0 × $20.00) + (2.0 × $10.00) + (10 × $0.15) = $41.50`
  - Network Egress: `1,000,000 × 20 KB ≈ 20.0 GB × $0.05 = $1.00`
  - Railway metered total = **`$242.50`** (exceeds `$20` included credit).

| Cost Category | Calculation | Monthly Cost (USD) |
|---|---|---:|
| Gemini `3.5-flash-lite` — Input | `1,300,000,000 tokens × ($0.30 / 1M)` | $390.00 |
| Gemini `3.5-flash-lite` — Output | `350,000,000 tokens × ($2.50 / 1M)` | $875.00 |
| Embeddings & Reranker API | Self-hosted across 4 replicas | $0.00 |
| Railway App Replicas (4×) | `(6.0 vCPU × $20) + (8.0 GB × $10)` | $200.00 |
| Railway Vector DB + Redis + Volume | `$20.00 + $20.00 + $1.50` | $41.50 |
| Railway Network Egress | `20.0 GB × $0.05` | $1.00 |
| **Estimated Total (Baseline)** | `$1,265.00 + $242.50` | **$1,507.50** |
| **Estimated Cost per User / Month** | `$1,507.50 / 100,000` | **$0.0151** |
| **Estimated Cost per Query (All-In)** | `$1,507.50 / 1,000,000` | **$0.00151** |

---

## 4. Summary Comparison Table

| Scenario | Monthly Queries | Gemini API Cost | Railway Infra Cost | Total / Month | Cost / User | Cost / Query |
|---|---:|---:|---:|---:|---:|---:|
| **1,000 Users (Hobby)** | 10,000 | $12.65 | $8.01 | **$20.66** | $0.0207 | $0.00207 |
| **10,000 Users (Pro)** | 100,000 | $126.50 | $40.40 | **$166.90** | $0.0167 | $0.00167 |
| **100,000 Users (Pro Baseline)** | 1,000,000 | $1,265.00 | $242.50 | **$1,507.50** | $0.0151 | $0.00151 |
| **100,000 Users (With 30% Redis Cache)** | 1,000,000 | $885.50 | $242.50 | **$1,128.00** | $0.0113 | $0.00113 |

---

## 5. Key Cost Drivers & Optimization Levers
1. **LLM Output Tokens Drive ~69% of API Spend:** At `$2.50/1M` output vs `$0.30/1M` input, keeping answers concise via `max_output_tokens=1024` and grounded prompts directly controls unit cost.
2. **Self-Hosted Embeddings & Reranking Save $2,000+/mo at 100K MAU:** Running `multilingual-e5-small` and `mmarco-mMiniLMv2` on Railway CPU avoids commercial reranker APIs (e.g., `$2.00 / 1,000 searches = $2,000/mo` at 1M queries).
3. **Redis Semantic Caching (-25.2% Total Cost at 100K MAU):** Technical documentation queries repeat heavily (CORS, JWT, `Depends`, `TestClient`). A conservative 30% cache hit rate reduces Scenario C total spend from **`$1,507.50`** to **`$1,128.00/month`**.
4. **Actual Free-Tier Development Cost:** During capstone development and evaluation, actual spend was **$0.00** using Google AI Studio's Free Tier and Railway's Trial/Hobby credit.
