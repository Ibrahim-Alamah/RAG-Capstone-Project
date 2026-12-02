# RAGAS Evaluation Report (20 Questions)

- **Evaluation Framework:** RAGAS
- **Generator & Judge LLM:** `gemini-3.5-flash-lite`
- **Embedding Model:** `intfloat/multilingual-e5-small`
- **Retrieval Mode:** `hybrid_rerank` (ChromaDB Dense + BM25 RRF + Cross-Encoder Reranking, Top-5)
- **Evaluation Set Size:** 20 questions (18 English + 2 Arabic)

## Aggregate RAGAS Scores

| Metric | Score (0.0 – 1.0) | Interpretation |
|---|---:|---|
| `faithfulness` | **0.9400** | Factual consistency of generated answers with retrieved context |
| `answer_relevancy` | **0.9687** | Relevance and completeness of generated answers to user questions |
| `context_precision` | **0.7841** | Ranking quality of relevant retrieved passages at top positions |
| `context_recall` | **0.7000** | Coverage of ground-truth information in the retrieved context |

## Per-Question Breakdown

| ID | Lang | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---|---:|---:|---:|---:|
| R01 | en | 1.0000 | 0.9784 | 1.0000 | 1.0000 |
| R02 | en | 1.0000 | N/A | 1.0000 | 1.0000 |
| R03 | en | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| R04 | en | 1.0000 | 0.9634 | 0.0000 | 0.0000 |
| R05 | en | 1.0000 | 0.9823 | 0.5889 | 1.0000 |
| R06 | en | 1.0000 | N/A | 0.0000 | 0.0000 |
| R07 | en | 1.0000 | N/A | 1.0000 | 1.0000 |
| R08 | en | 1.0000 | N/A | 1.0000 | 0.5000 |
| R09 | en | 0.0000 | N/A | 0.0000 | 0.0000 |
| R10 | en | 1.0000 | N/A | 0.7000 | 1.0000 |
| R11 | en | 1.0000 | N/A | 1.0000 | 0.5000 |
| R12 | en | 1.0000 | 0.8774 | 1.0000 | 1.0000 |
| R13 | en | 1.0000 | 0.9745 | 1.0000 | 1.0000 |
| R14 | en | 1.0000 | N/A | 0.8042 | 1.0000 |
| R15 | en | 1.0000 | 0.9987 | 1.0000 | 1.0000 |
| R16 | en | 1.0000 | N/A | 1.0000 | 1.0000 |
| R17 | en | 0.8000 | 0.9839 | 1.0000 | 1.0000 |
| R18 | en | 1.0000 | 0.9970 | 0.5889 | 1.0000 |
| R19 | ar | 1.0000 | N/A | 1.0000 | 0.0000 |
| R20 | ar | 1.0000 | 0.9317 | 1.0000 | 0.0000 |
