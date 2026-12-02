"""
Document Ingestion Pipeline for the FastAPI Bilingual RAG System.

Pipeline stages:
1. Load 20 authentic FastAPI Markdown documents from data/raw/ using data/manifest.json.
2. Clean MkDocs-specific directives, anchor IDs, and inline terminal HTML noise while
   preserving headings, prose, and code blocks.
3. Section-aware Markdown chunking followed by overlapping recursive splitting.
4. Compute dense multilingual embeddings using `intfloat/multilingual-e5-small`
   with the required `"passage: "` prefix.
5. Persist embeddings & metadata in ChromaDB and save tokenized chunk corpus for BM25.
"""

from __future__ import annotations

import html
import json
import re
import shutil
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List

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


def clean_markdown(raw_text: str) -> str:
    """Remove MkDocs directives and inline HTML tags while keeping technical content."""
    text = raw_text.replace("\r\n", "\n")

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
            # Clear deeper headings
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
        return [text.strip()] if text.strip() else []

    paragraphs = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            # Flush current buffer first
            if current:
                chunks.append(current.strip())
                current = ""
            # Split oversized paragraph by sentences or lines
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
                    # If single sentence exceeds chunk_size, hard slice with overlap
                    if len(sent) > chunk_size:
                        start = 0
                        while start < len(sent):
                            end = start + chunk_size
                            chunks.append(sent[start:end].strip())
                            start = max(end - chunk_overlap, end) if end >= len(sent) else end - chunk_overlap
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
                # Start next chunk with overlap context + paragraph
                current = f"{overlap_tail}\n\n{para}".strip() if overlap_tail else para
                if len(current) > chunk_size:
                    current = para

    if current:
        chunks.append(current.strip())

    return [c for c in chunks if len(c) >= MIN_CHUNK_CHARS]


def build_chunks(
    chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP
) -> List[ChunkRecord]:
    """Load manifest and raw docs, clean them, and produce section-aware chunks."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_chunks: List[ChunkRecord] = []

    for doc in manifest["documents"]:
        raw_path = RAW_DOCS_DIR / doc["filename"]
        raw_text = raw_path.read_text(encoding="utf-8")
        cleaned = clean_markdown(raw_text)
        sections = split_by_markdown_headings(cleaned, doc["title"])

        doc_chunk_idx = 0
        for section_heading, section_text in sections:
            split_pieces = recursive_split_text(
                section_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
            for piece in split_pieces:
                # Prepend contextual header for better dense & lexical retrieval
                contextualized_text = (
                    f"Document: {doc['title']} | Section: {section_heading}\n\n{piece}"
                )
                chunk_id = f"{doc['doc_id']}__chunk_{doc_chunk_idx:03d}"
                all_chunks.append(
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

    return all_chunks


def run_ingestion(
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    reset: bool = True,
) -> dict:
    """Execute full ingestion into ChromaDB and BM25 JSON store."""
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    if reset and CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)

    chunks = build_chunks(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    print(f"[Ingestion] Built {len(chunks)} chunks from 20 documents.")

    print(f"[Ingestion] Loading embedding model: {EMBEDDING_MODEL_NAME}")
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)

    # E5 family requires "passage: " prefix for indexed passages
    passages_for_embedding = [f"passage: {c.text}" for c in chunks]
    embeddings = embedder.encode(
        passages_for_embedding,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name=CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # Insert in batches
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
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

    # Save BM25 corpus for fast lexical hybrid retrieval
    bm25_payload = [asdict(c) for c in chunks]
    BM25_CORPUS_PATH.write_text(
        json.dumps(bm25_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    stats = {
        "document_count": 20,
        "chunk_count": len(chunks),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_dimension": int(embeddings.shape[1]),
        "vector_db": "ChromaDB (PersistentClient, cosine HNSW)",
        "chroma_collection": CHROMA_COLLECTION_NAME,
        "avg_chunk_chars": round(sum(len(c.text) for c in chunks) / len(chunks), 1),
    }
    stats_path = VECTOR_STORE_DIR / "ingestion_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[Ingestion] Completed successfully: {json.dumps(stats, indent=2)}")
    return stats


if __name__ == "__main__":
    run_ingestion()
