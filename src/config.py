"""Centralized configuration for the FastAPI Bilingual RAG system."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Avoid hf_xet transient CAS errors on Windows and suppress symlink warnings
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DOCS_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "manifest.json"
VECTOR_STORE_DIR = ROOT_DIR / "vector_store"
CHROMA_DIR = VECTOR_STORE_DIR / "chroma_db"
BM25_CORPUS_PATH = VECTOR_STORE_DIR / "bm25_corpus.json"
EVAL_DIR = ROOT_DIR / "evaluation"

# Models
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "intfloat/multilingual-e5-small")
RERANKER_MODEL_NAME = os.getenv(
    "RERANKER_MODEL_NAME", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
)
GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Vector Store
CHROMA_COLLECTION_NAME = "fastapi_docs_v1"

# Chunking hyperparameters (Section-aware Markdown + Recursive splitter)
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
MIN_CHUNK_CHARS = 80

# Retrieval hyperparameters
TOP_K_DENSE = 15
TOP_K_BM25 = 15
RRF_K = 60
DENSE_WEIGHT = 0.65
BM25_WEIGHT = 0.35
TOP_K_FINAL = 5
