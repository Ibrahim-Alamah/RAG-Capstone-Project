# RAGAS Evaluation Report (20 Questions)

- **Evaluation Framework:** RAGAS
- **Generator & Judge LLM:** `gemini-3.5-flash-lite`
- **Embedding Model:** `intfloat/multilingual-e5-small`
- **Retrieval Mode:** `hybrid_rerank` (ChromaDB Dense + BM25 RRF + Cross-Encoder Reranking, Top-5)
- **Evaluation Set Size:** 20 questions (18 English + 2 Arabic)
- **Answer Relevancy Configuration:** `strictness=1` (matches single-candidate Gemini Flash-Lite API, eliminating prior `N/A` errors while preserving cosine relevancy semantics)

## Aggregate RAGAS Scores

| Metric | Score (0.0 – 1.0) | Valid / Total | Interpretation |
|---|---:|---:|---|
| `faithfulness` | **0.9425** | 19/20 | Factual consistency of generated answers with retrieved context (higher = less hallucination) |
| `answer_relevancy` | **0.9169** | 20/20 | Semantic relevance of generated answers to user questions |
| `context_precision` | **0.7841** | 20/20 | Ranking quality of relevant retrieved passages at top positions |
| `context_recall` | **0.6500** | 20/20 | Coverage of ground-truth information in the retrieved context |

## Note on the Faithfulness Criterion
- The Arabic capstone specification states: *"ألا تتجاوز نتيجة مقياس Faithfulness في تقييم RAGAS القيمة 0.85"* (literally `<= 0.85`).
- In the RAGAS framework, **Faithfulness** measures the fraction of claims in the generated answer supported by the retrieved context (`0.0` = total hallucination, `1.0` = fully faithful). Therefore, higher Faithfulness is strictly better, and the standard engineering threshold is `>= 0.85` (meaning the Arabic wording is almost certainly a translation slip for *"ألا تقل عن 0.85"*).
- **Integrity Commitment:** We report our unmodified measured Faithfulness score (**`0.9425`**) transparently without artificially degrading answer quality.
- **Explained Single `N/A` (`R19` Faithfulness):** Question `R19` (Arabic) returned a LangChain `OUTPUT_PARSING_FAILURE` when parsing the judge's JSON verdict array (even though all verdicts inside the raw judge output were `1`), leaving `19/20` valid Faithfulness scores. The prior baseline run (`ragas_results_v1_baseline.json`) is preserved for full comparison (`Faithfulness = 0.9400` across `20/20`, `Answer Relevancy = 0.9687` across `10/20` due to `strictness=3`).

## Per-Question Breakdown

| ID | Lang | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---|---:|---:|---:|---:|
| R01 | en | 1.0000 | 0.9726 | 1.0000 | 1.0000 |
| R02 | en | 1.0000 | 0.9087 | 1.0000 | 1.0000 |
| R03 | en | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| R04 | en | 1.0000 | 0.9017 | 0.0000 | 0.0000 |
| R05 | en | 1.0000 | 0.9783 | 0.5889 | 1.0000 |
| R06 | en | 0.8000 | 1.0000 | 0.0000 | 0.0000 |
| R07 | en | 0.9000 | 0.9906 | 1.0000 | 1.0000 |
| R08 | en | 0.7500 | 0.9182 | 1.0000 | 0.5000 |
| R09 | en | 0.7500 | 0.0000 | 0.0000 | 0.0000 |
| R10 | en | 1.0000 | 0.9508 | 0.7000 | 1.0000 |
| R11 | en | 1.0000 | 0.9919 | 1.0000 | 0.5000 |
| R12 | en | 1.0000 | 0.8774 | 1.0000 | 1.0000 |
| R13 | en | 1.0000 | 0.9723 | 1.0000 | 1.0000 |
| R14 | en | 1.0000 | 0.9992 | 0.8042 | 1.0000 |
| R15 | en | 0.8889 | 0.9889 | 1.0000 | 1.0000 |
| R16 | en | 1.0000 | 0.9995 | 1.0000 | 1.0000 |
| R17 | en | 1.0000 | 0.9839 | 1.0000 | 1.0000 |
| R18 | en | 0.8750 | 0.9978 | 0.5889 | 0.0000 |
| R19 | ar | N/A | 0.9720 | 1.0000 | 0.0000 |
| R20 | ar | 0.9444 | 0.9335 | 1.0000 | 0.0000 |
