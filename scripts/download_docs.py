"""
Reproducible script to download 20 authentic, MIT-licensed official FastAPI
documentation files directly from the official fastapi/fastapi GitHub repository.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE_RAW_URL = "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs"
BASE_WEB_URL = "https://fastapi.tiangolo.com"

DOCUMENTS = [
    {
        "doc_id": "doc_01_first_steps",
        "filename": "01_first_steps.md",
        "title": "First Steps",
        "category": "Core Fundamentals",
        "repo_path": "tutorial/first-steps.md",
        "web_path": "tutorial/first-steps/",
    },
    {
        "doc_id": "doc_02_path_params",
        "filename": "02_path_params.md",
        "title": "Path Parameters",
        "category": "Request Handling",
        "repo_path": "tutorial/path-params.md",
        "web_path": "tutorial/path-params/",
    },
    {
        "doc_id": "doc_03_query_params",
        "filename": "03_query_params.md",
        "title": "Query Parameters",
        "category": "Request Handling",
        "repo_path": "tutorial/query-params.md",
        "web_path": "tutorial/query-params/",
    },
    {
        "doc_id": "doc_04_request_body",
        "filename": "04_request_body.md",
        "title": "Request Body",
        "category": "Request Handling",
        "repo_path": "tutorial/body.md",
        "web_path": "tutorial/body/",
    },
    {
        "doc_id": "doc_05_response_model",
        "filename": "05_response_model.md",
        "title": "Response Model - Return Type",
        "category": "Response & Validation",
        "repo_path": "tutorial/response-model.md",
        "web_path": "tutorial/response-model/",
    },
    {
        "doc_id": "doc_06_handling_errors",
        "filename": "06_handling_errors.md",
        "title": "Handling Errors",
        "category": "Response & Validation",
        "repo_path": "tutorial/handling-errors.md",
        "web_path": "tutorial/handling-errors/",
    },
    {
        "doc_id": "doc_07_dependencies",
        "filename": "07_dependencies.md",
        "title": "Dependencies - First Steps",
        "category": "Dependency Injection",
        "repo_path": "tutorial/dependencies/index.md",
        "web_path": "tutorial/dependencies/",
    },
    {
        "doc_id": "doc_08_dependencies_yield",
        "filename": "08_dependencies_yield.md",
        "title": "Dependencies with yield",
        "category": "Dependency Injection",
        "repo_path": "tutorial/dependencies/dependencies-with-yield.md",
        "web_path": "tutorial/dependencies/dependencies-with-yield/",
    },
    {
        "doc_id": "doc_09_security_intro",
        "filename": "09_security_intro.md",
        "title": "Security - First Steps",
        "category": "Security & Authentication",
        "repo_path": "tutorial/security/first-steps.md",
        "web_path": "tutorial/security/first-steps/",
    },
    {
        "doc_id": "doc_10_security_oauth2_jwt",
        "filename": "10_security_oauth2_jwt.md",
        "title": "OAuth2 with Password (and hashing), Bearer with JWT tokens",
        "category": "Security & Authentication",
        "repo_path": "tutorial/security/oauth2-jwt.md",
        "web_path": "tutorial/security/oauth2-jwt/",
    },
    {
        "doc_id": "doc_11_middleware",
        "filename": "11_middleware.md",
        "title": "Middleware",
        "category": "Application Architecture",
        "repo_path": "tutorial/middleware.md",
        "web_path": "tutorial/middleware/",
    },
    {
        "doc_id": "doc_12_cors",
        "filename": "12_cors.md",
        "title": "CORS (Cross-Origin Resource Sharing)",
        "category": "Security & Authentication",
        "repo_path": "tutorial/cors.md",
        "web_path": "tutorial/cors/",
    },
    {
        "doc_id": "doc_13_sql_databases",
        "filename": "13_sql_databases.md",
        "title": "SQL (Relational) Databases",
        "category": "Data Persistence",
        "repo_path": "tutorial/sql-databases.md",
        "web_path": "tutorial/sql-databases/",
    },
    {
        "doc_id": "doc_14_bigger_applications",
        "filename": "14_bigger_applications.md",
        "title": "Bigger Applications - Multiple Files",
        "category": "Application Architecture",
        "repo_path": "tutorial/bigger-applications.md",
        "web_path": "tutorial/bigger-applications/",
    },
    {
        "doc_id": "doc_15_background_tasks",
        "filename": "15_background_tasks.md",
        "title": "Background Tasks",
        "category": "Async & Background Processing",
        "repo_path": "tutorial/background-tasks.md",
        "web_path": "tutorial/background-tasks/",
    },
    {
        "doc_id": "doc_16_testing",
        "filename": "16_testing.md",
        "title": "Testing",
        "category": "Quality & Testing",
        "repo_path": "tutorial/testing.md",
        "web_path": "tutorial/testing/",
    },
    {
        "doc_id": "doc_17_async",
        "filename": "17_async.md",
        "title": "Concurrency and async / await",
        "category": "Async & Background Processing",
        "repo_path": "async.md",
        "web_path": "async/",
    },
    {
        "doc_id": "doc_18_websockets",
        "filename": "18_websockets.md",
        "title": "WebSockets",
        "category": "Advanced Features",
        "repo_path": "advanced/websockets.md",
        "web_path": "advanced/websockets/",
    },
    {
        "doc_id": "doc_19_events_lifespan",
        "filename": "19_events_lifespan.md",
        "title": "Lifespan Events",
        "category": "Application Architecture",
        "repo_path": "advanced/events.md",
        "web_path": "advanced/events/",
    },
    {
        "doc_id": "doc_20_deployment_concepts",
        "filename": "20_deployment_concepts.md",
        "title": "Deployments Concepts",
        "category": "Deployment & Production",
        "repo_path": "deployment/concepts.md",
        "web_path": "deployment/concepts/",
    },
]


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries = []
    total_words = 0
    total_bytes = 0

    for doc in DOCUMENTS:
        raw_url = f"{BASE_RAW_URL}/{doc['repo_path']}"
        web_url = f"{BASE_WEB_URL}/{doc['web_path']}"
        req = urllib.request.Request(
            raw_url,
            headers={"User-Agent": "FastAPI-RAG-Capstone/1.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Failed to download {raw_url}: HTTP {resp.status}")
            content_bytes = resp.read()

        text = content_bytes.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        out_path = raw_dir / doc["filename"]
        with out_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)

        sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
        words = len(text.split())
        total_words += words
        total_bytes += len(content_bytes)

        manifest_entries.append(
            {
                "doc_id": doc["doc_id"],
                "filename": doc["filename"],
                "title": doc["title"],
                "category": doc["category"],
                "source_raw_url": raw_url,
                "source_web_url": web_url,
                "license": "MIT",
                "word_count": words,
                "byte_size": len(content_bytes),
                "sha256": sha256,
            }
        )
        print(f"[OK] {doc['filename']:28s} | {words:5d} words | {len(content_bytes):6d} bytes")

    manifest = {
        "domain": "FastAPI Backend Engineering (Official Documentation)",
        "source_repository": "https://github.com/fastapi/fastapi",
        "license": "MIT",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "document_count": len(manifest_entries),
        "total_words": total_words,
        "total_bytes": total_bytes,
        "documents": manifest_entries,
    }

    manifest_path = root / "data" / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nDownloaded {len(manifest_entries)} documents ({total_words:,} words, {total_bytes:,} bytes).")
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
