# Retrieval Evaluation Report (30 Golden Questions — Recall@5 & MRR@5)

This report documents real, measured retrieval performance on **30 Golden Questions** (20 English + 10 Arabic) covering all 20 official FastAPI documents.

## Summary Comparison Across Retrieval Strategies

| Retrieval Strategy | Recall@5 (All 30) | Hits@5 | MRR@5 | English Recall@5 (20) | Arabic Recall@5 (10) |
|---|---:|---:|---:|---:|---:|
| `bm25` | **1.0000** | 30/30 | 0.9833 | 1.0000 (20/20) | 1.0000 (10/10) |
| `dense` | **1.0000** | 30/30 | 0.9500 | 1.0000 (20/20) | 1.0000 (10/10) |
| `hybrid` | **1.0000** | 30/30 | 0.9500 | 1.0000 (20/20) | 1.0000 (10/10) |
| `hybrid_rerank` | **1.0000** | 30/30 | 0.9833 | 1.0000 (20/20) | 1.0000 (10/10) |

## Key Observations (Based on Measured Results)
- **All 4 retrieval modes achieved `Recall@5 = 1.0000` (30/30)** across both the 20 English and 10 Arabic developer queries.
- **Why BM25 performed strongly even on Arabic queries:** Real-world Arabic software engineering queries naturally retain standard technical identifiers (`CORSMiddleware`, `SQLModel`, `APIRouter`, `yield`, `JWT`), giving BM25 exact lexical anchors alongside contextualized `Document | Section` chunk headers.
- **Cross-Encoder Reranking Impact (`MRR@5` +0.0333):** Adding `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` over Hybrid RRF improved **MRR@5 from `0.9500` to `0.9833`**, placing the target document at **Rank #1** for 29 of 30 queries (and Rank #2 for the remaining 1 query).
- **Why `hybrid_rerank` is selected for production:** It retains the semantic cross-lingual robustness of `multilingual-e5-small` (for Arabic queries without English keywords) while matching BM25's top-rank precision (`0.9833` MRR@5).

## Missed Queries in Final Mode (`hybrid_rerank`): 0
None — 100% of the 30 Golden Questions retrieved the expected source document in the top 5 results.
