"""
Incremental, Fault-Tolerant Document Ingestion Pipeline for the FastAPI Bilingual RAG System.

Pipeline stages:
1. Load document manifest and read raw Markdown files with per-document error isolation
   (a single unreadable or corrupted file is logged and skipped without losing other docs).
2. Normalize line endings (LF) before computing SHA-256 fingerprints so Windows CRLF
   and Linux LF produce identical hashes.
3. Incremental change detection via `ingestion_state.json`:
   - Unchanged documents are skipped (no duplicate chunks, no wasted re-embedding).
   - Modified documents have their previous chunks cleanly replaced in ChromaDB and BM25.
   - New documents are chunked, embedded with `intfloat/multilingual-e5-small` ("passage: "),
     and upserted into ChromaDB + BM25 JSON corpus.
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import (
    BM25_CORPUS_PATH,
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL_NAME,
    MANIFEST_PATH,
    MIN_CHUNK_CHARS,
    RAW_DOCS_DIR,
    VECTOR_STORE_DIR,
)

logger = logging.getLogger(__name__)
INGESTION_STATE_PATH = VECTOR_STORE_DIR / "ingestion_state.json"


@dataclass
class ChunkRecord:
    chunk_id: str
    doc_id: str
    title: str
    category: str
    section_heading: str
    source_web_url: str
    chunk_index: int
    text: str


def compute_normalized_sha256(raw_bytes: bytes) -> str:
    """Compute SHA-256 after normalizing CRLF/CR to LF for cross-platform consistency."""
    normalized = raw_bytes.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(normalized).hexdigest()


def clean_markdown(raw_text: str) -> str:
    """Remove MkDocs directives and inline HTML tags while keeping technical content."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove MkDocs code include directives like {* ../../docs_src/... *}
    text = re.sub(r"\{\*.*?\*\}", "", text, flags=re.DOTALL)

    # Remove MkDocs heading anchor IDs like { #first-steps }
    text = re.sub(r"\s*\{\s*#[^}]+\}", "", text)

    # Remove MkDocs admonition / tab fence lines like /// tip, /// note | Title, ///
    text = re.sub(r"^///[^\n]*$", "", text, flags=re.MULTILINE)

    # Remove HTML comments
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)

    # Remove HTML tags used inside FastAPI terminal blocks (<div class="termy">, <font>, <span>, etc.)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)

    # Remove Markdown image links like ![alt](img/...)
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text)

    # Convert Markdown links [label](url) -> label (keeping readable text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

    # Normalize excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_by_markdown_headings(cleaned_text: str, doc_title: str) -> List[tuple[str, str]]:
    """Split a Markdown document into (section_heading, section_text) pairs."""
    lines = cleaned_text.split("\n")
    sections: List[tuple[str, str]] = []
    heading_stack: dict[int, str] = {}
    current_heading = doc_title
    buffer: List[str] = []

    heading_pattern = re.compile(r"^(#{1,4})\s+(.+)$")

    for line in lines:
        m = heading_pattern.match(line.strip())
        if m:
            if buffer:
                section_body = "\n".join(buffer).strip()
                if section_body:
                    sections.append((current_heading, section_body))
                buffer = []
            level = len(m.group(1))
            heading_text = m.group(2).strip()
            heading_stack[level] = heading_text
            for deeper in [k for k in heading_stack if k > level]:
                del heading_stack[deeper]
            current_heading = " > ".join(
                heading_stack[k] for k in sorted(heading_stack.keys())
            )
            buffer.append(line)
        else:
            buffer.append(line)

    if buffer:
        section_body = "\n".join(buffer).strip()
        if section_body:
            sections.append((current_heading, section_body))

    return sections


def recursive_split_text(
    text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP
) -> List[str]:
    """Split a section into overlapping chunks respecting paragraph & sentence boundaries."""
    if len(text) <= chunk_size:
        return [text.strip()] if len(text.strip()) >= MIN_CHUNK_CHARS else []

    paragraphs = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            sentences = re.split(r"(?<=[.!?])\s+|\n", para)
            sub_buf = ""
            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue
                if len(sub_buf) + len(sent) + 1 <= chunk_size:
                    sub_buf = f"{sub_buf} {sent}".strip() if sub_buf else sent
                else:
                    if sub_buf:
                        chunks.append(sub_buf.strip())
                    if len(sent) > chunk_size:
                        start = 0
                        while start < len(sent):
                            end = start + chunk_size
                            chunks.append(sent[start:end].strip())
                            start = (
                                max(end - chunk_overlap, end)
                                if end >= len(sent)
                                else end - chunk_overlap
                            )
                        sub_buf = ""
                    else:
                        overlap_tail = sub_buf[-chunk_overlap:] if sub_buf else ""
                        sub_buf = f"{overlap_tail} {sent}".strip()
            if sub_buf:
                chunks.append(sub_buf.strip())
        else:
            candidate = f"{current}\n\n{para}".strip() if current else para
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current.strip())
                overlap_tail = current[-chunk_overlap:] if current else ""
                current = f"{overlap_tail}\n\n{para}".strip() if overlap_tail else para
                if len(current) > chunk_size:
                    current = para

    if current:
        chunks.append(current.strip())

    return [c for c in chunks if len(c) >= MIN_CHUNK_CHARS]


def chunk_single_document(
    doc: dict,
    raw_text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[ChunkRecord]:
    """Clean and split a single document into contextualized ChunkRecords."""
    cleaned = clean_markdown(raw_text)
    if not cleaned:
        return []
    sections = split_by_markdown_headings(cleaned, doc["title"])
    doc_chunks: List[ChunkRecord] = []
    doc_chunk_idx = 0

    for section_heading, section_text in sections:
        split_pieces = recursive_split_text(
            section_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        for piece in split_pieces:
            contextualized_text = (
                f"Document: {doc['title']} | Section: {section_heading}\n\n{piece}"
            )
            chunk_id = f"{doc['doc_id']}__chunk_{doc_chunk_idx:03d}"
            doc_chunks.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    doc_id=doc["doc_id"],
                    title=doc["title"],
                    category=doc["category"],
                    section_heading=section_heading,
                    source_web_url=doc["source_web_url"],
                    chunk_index=doc_chunk_idx,
                    text=contextualized_text,
                )
            )
            doc_chunk_idx += 1

    return doc_chunks


def build_chunks(
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    manifest_path: Path = MANIFEST_PATH,
    raw_docs_dir: Path = RAW_DOCS_DIR,
) -> List[ChunkRecord]:
    """Load manifest and raw docs with error isolation, returning all valid chunks."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_chunks: List[ChunkRecord] = []

    for doc in manifest["documents"]:
        raw_path = raw_docs_dir / doc["filename"]
        try:
            raw_bytes = raw_path.read_bytes()
            raw_text = raw_bytes.decode("utf-8")
        except Exception as exc:
            logger.error("Failed to read %s (%s): %s", doc["doc_id"], raw_path, exc)
            continue
        all_chunks.extend(
            chunk_single_document(
                doc, raw_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
        )

    return all_chunks


def run_ingestion(
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    reset: bool = False,
    manifest_path: Path = MANIFEST_PATH,
    raw_docs_dir: Path = RAW_DOCS_DIR,
    vector_store_dir: Path = VECTOR_STORE_DIR,
    embedder: Optional[SentenceTransformer] = None,
) -> dict:
    """
    Execute incremental, fault-tolerant ingestion into ChromaDB and BM25 JSON store.

    - When `reset=False` (default), unchanged documents (matching LF-normalized SHA-256)
      are skipped; modified documents have their previous chunks cleanly replaced.
    - When `reset=True`, the existing ChromaDB directory and state file are rebuilt cleanly.
    """
    vector_store_dir.mkdir(parents=True, exist_ok=True)
    chroma_dir = vector_store_dir / "chroma_db"
    bm25_path = vector_store_dir / "bm25_corpus.json"
    state_path = vector_store_dir / "ingestion_state.json"
    stats_path = vector_store_dir / "ingestion_stats.json"

    if reset:
        if chroma_dir.exists():
            shutil.rmtree(chroma_dir)
        if state_path.exists():
            state_path.unlink()
        if bm25_path.exists():
            bm25_path.unlink()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Load previous incremental state & BM25 corpus if available
    prev_state: Dict[str, dict] = {}
    if state_path.exists():
        try:
            prev_state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Corrupted ingestion_state.json, rebuilding state: %s", exc)
            prev_state = {}

    existing_bm25_by_doc: Dict[str, List[dict]] = {}
    if bm25_path.exists():
        try:
            for rec in json.loads(bm25_path.read_text(encoding="utf-8")):
                existing_bm25_by_doc.setdefault(rec["doc_id"], []).append(rec)
        except Exception as exc:
            logger.warning("Corrupted bm25_corpus.json, rebuilding BM25 corpus: %s", exc)
            existing_bm25_by_doc = {}

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_or_create_collection(
        name=CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    skipped_docs: List[str] = []
    updated_docs: List[str] = []
    new_docs: List[str] = []
    failed_docs: List[dict] = []
    chunks_to_upsert: List[ChunkRecord] = []
    new_state: Dict[str, dict] = dict(prev_state)
    new_bm25_by_doc: Dict[str, List[dict]] = dict(existing_bm25_by_doc)

    for doc in manifest["documents"]:
        doc_id = doc["doc_id"]
        raw_path = raw_docs_dir / doc["filename"]
        try:
            raw_bytes = raw_path.read_bytes()
            if not raw_bytes.strip():
                raise ValueError("Document file is empty")
            raw_text = raw_bytes.decode("utf-8")
            norm_sha = compute_normalized_sha256(raw_bytes)
        except Exception as exc:
            err_entry = {"doc_id": doc_id, "filename": doc["filename"], "error": str(exc)}
            failed_docs.append(err_entry)
            logger.error("Skipping unreadable document %s: %s", doc["filename"], exc)
            continue

        prev_entry = prev_state.get(doc_id)
        if (
            not reset
            and prev_entry
            and prev_entry.get("sha256") == norm_sha
            and doc_id in existing_bm25_by_doc
        ):
            skipped_docs.append(doc_id)
            continue

        doc_chunks = chunk_single_document(
            doc, raw_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        if not doc_chunks:
            failed_docs.append(
                {"doc_id": doc_id, "filename": doc["filename"], "error": "Produced 0 valid chunks"}
            )
            continue

        # Delete stale chunks for this doc_id before inserting updated chunks
        if prev_entry or collection.get(where={"doc_id": doc_id}).get("ids"):
            collection.delete(where={"doc_id": doc_id})
            updated_docs.append(doc_id)
        else:
            new_docs.append(doc_id)

        chunks_to_upsert.extend(doc_chunks)
        new_bm25_by_doc[doc_id] = [asdict(c) for c in doc_chunks]
        new_state[doc_id] = {
            "filename": doc["filename"],
            "sha256": norm_sha,
            "chunk_count": len(doc_chunks),
            "chunk_ids": [c.chunk_id for c in doc_chunks],
        }

    embedding_dim = 384
    if chunks_to_upsert:
        active_embedder = embedder or SentenceTransformer(EMBEDDING_MODEL_NAME)
        passages_for_embedding = [f"passage: {c.text}" for c in chunks_to_upsert]
        embeddings = active_embedder.encode(
            passages_for_embedding,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embedding_dim = int(embeddings.shape[1])

        batch_size = 100
        for i in range(0, len(chunks_to_upsert), batch_size):
            batch = chunks_to_upsert[i : i + batch_size]
            batch_embs = embeddings[i : i + batch_size].tolist()
            collection.upsert(
                ids=[c.chunk_id for c in batch],
                embeddings=batch_embs,
                documents=[c.text for c in batch],
                metadatas=[
                    {
                        "doc_id": c.doc_id,
                        "title": c.title,
                        "category": c.category,
                        "section_heading": c.section_heading,
                        "source_web_url": c.source_web_url,
                        "chunk_index": c.chunk_index,
                    }
                    for c in batch
                ],
            )

    # Persist unified BM25 corpus ordered deterministically by manifest doc order
    ordered_bm25: List[dict] = []
    for doc in manifest["documents"]:
        ordered_bm25.extend(new_bm25_by_doc.get(doc["doc_id"], []))

    bm25_path.write_text(
        json.dumps(ordered_bm25, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    state_path.write_text(
        json.dumps(new_state, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    total_chunks = len(ordered_bm25)
    stats = {
        "document_count": len(new_state),
        "chunk_count": total_chunks,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_dimension": embedding_dim,
        "vector_db": "ChromaDB (PersistentClient, cosine HNSW)",
        "chroma_collection": CHROMA_COLLECTION_NAME,
        "avg_chunk_chars": round(
            sum(len(c["text"]) for c in ordered_bm25) / total_chunks, 1
        )
        if total_chunks
        else 0.0,
        "new_docs": len(new_docs),
        "updated_docs": len(updated_docs),
        "skipped_docs": len(skipped_docs),
        "failed_docs": failed_docs,
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Ingestion] Summary: {json.dumps(stats, indent=2, ensure_ascii=False)}")
    return stats


if __name__ == "__main__":
    run_ingestion(reset=False)
