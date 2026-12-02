"""
Hybrid Retrieval & Cross-Encoder Reranking Engine.

Combines:
1. Dense semantic search (ChromaDB cosine similarity with intfloat/multilingual-e5-small).
2. Sparse lexical search (BM25Okapi over contextualized Markdown chunks).
3. Weighted Reciprocal Rank Fusion (RRF) to merge dense and lexical rankings.
4. Multilingual Cross-Encoder reranking (cross-encoder/mmarco-mMiniLMv2-L12-H384-v1).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.config import (
    BM25_CORPUS_PATH,
    BM25_WEIGHT,
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    DENSE_WEIGHT,
    EMBEDDING_MODEL_NAME,
    RERANKER_MODEL_NAME,
    RRF_K,
    TOP_K_BM25,
    TOP_K_DENSE,
    TOP_K_FINAL,
)


def tokenize(text: str) -> List[str]:
    """Tokenize English identifiers/words and Arabic words for BM25."""
    return re.findall(r"[a-z0-9_]+|[\u0600-\u06FF]+", text.lower())


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    title: str
    category: str
    section_heading: str
    source_web_url: str
    text: str
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None


class HybridRetriever:
    """Hybrid (Dense + BM25 + Weighted RRF) retriever with Cross-Encoder reranking."""

    def __init__(
        self,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
        reranker_model_name: str = RERANKER_MODEL_NAME,
        load_reranker: bool = True,
    ) -> None:
        if not CHROMA_DIR.exists() or not BM25_CORPUS_PATH.exists():
            raise FileNotFoundError(
                "Vector store or BM25 corpus not found. Run `python -m src.ingest` first."
            )

        self.embedder = SentenceTransformer(embedding_model_name)
        self.reranker = (
            CrossEncoder(reranker_model_name) if load_reranker else None
        )

        self.chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.chroma_client.get_collection(CHROMA_COLLECTION_NAME)

        corpus_records = json.loads(BM25_CORPUS_PATH.read_text(encoding="utf-8"))
        self.corpus_by_id: Dict[str, dict] = {
            rec["chunk_id"]: rec for rec in corpus_records
        }
        self.corpus_list: List[dict] = corpus_records
        tokenized_corpus = [tokenize(rec["text"]) for rec in corpus_records]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _dense_search(self, query: str, top_k: int) -> List[tuple[str, int]]:
        q_emb = self.embedder.encode(
            f"query: {query}", normalize_embeddings=True
        ).tolist()
        results = self.collection.query(
            query_embeddings=[q_emb],
            n_results=min(top_k, len(self.corpus_list)),
        )
        ids = results["ids"][0]
        return [(cid, rank + 1) for rank, cid in enumerate(ids)]

    def _bm25_search(self, query: str, top_k: int) -> List[tuple[str, int]]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        ranked_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:top_k]
        # Keep only documents with positive BM25 score
        results = []
        for rank_idx, doc_idx in enumerate(ranked_indices, start=1):
            if scores[doc_idx] > 0:
                results.append((self.corpus_list[doc_idx]["chunk_id"], rank_idx))
        return results

    def retrieve(
        self,
        query: str,
        top_k: int = TOP_K_FINAL,
        mode: str = "hybrid_rerank",
        top_k_dense: int = TOP_K_DENSE,
        top_k_bm25: int = TOP_K_BM25,
        dense_weight: float = DENSE_WEIGHT,
        bm25_weight: float = BM25_WEIGHT,
        rrf_k: int = RRF_K,
    ) -> List[RetrievedChunk]:
        """
        Retrieve relevant chunks using the selected mode:
        - "dense": Dense vector search only.
        - "bm25": Sparse BM25 search only.
        - "hybrid": Dense + BM25 merged via weighted RRF.
        - "hybrid_rerank": Hybrid RRF candidates reranked by Cross-Encoder.
        """
        candidates: Dict[str, RetrievedChunk] = {}

        def _get_or_create(cid: str) -> RetrievedChunk:
            if cid not in candidates:
                rec = self.corpus_by_id[cid]
                candidates[cid] = RetrievedChunk(
                    chunk_id=rec["chunk_id"],
                    doc_id=rec["doc_id"],
                    title=rec["title"],
                    category=rec["category"],
                    section_heading=rec["section_heading"],
                    source_web_url=rec["source_web_url"],
                    text=rec["text"],
                )
            return candidates[cid]

        if mode in ("dense", "hybrid", "hybrid_rerank"):
            dense_hits = self._dense_search(query, top_k_dense)
            for cid, rank in dense_hits:
                chunk = _get_or_create(cid)
                chunk.dense_rank = rank
                chunk.rrf_score += dense_weight * (1.0 / (rrf_k + rank))

        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            bm25_hits = self._bm25_search(query, top_k_bm25)
            for cid, rank in bm25_hits:
                chunk = _get_or_create(cid)
                chunk.bm25_rank = rank
                chunk.rrf_score += bm25_weight * (1.0 / (rrf_k + rank))

        ranked = sorted(
            candidates.values(), key=lambda c: c.rrf_score, reverse=True
        )

        if mode == "hybrid_rerank" and self.reranker is not None and ranked:
            rerank_pool = ranked[: max(top_k * 3, 15)]
            pairs = [(query, c.text) for c in rerank_pool]
            scores = self.reranker.predict(pairs)
            for chunk, score in zip(rerank_pool, scores):
                chunk.rerank_score = float(score)
            ranked = sorted(
                rerank_pool,
                key=lambda c: (
                    c.rerank_score if c.rerank_score is not None else -1e9
                ),
                reverse=True,
            )

        return ranked[:top_k]
