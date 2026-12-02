"""
Verify the 5 default test questions against the live RAG pipeline (Hybrid + Rerank + Gemini)
to confirm the system answers at least 3/5 questions accurately with real citations.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv()

from src.config import EVAL_DIR
from src.generator import GeminiGenerator
from src.retriever import HybridRetriever

TEST_QUESTIONS = [
    ("en", "How do dependencies with yield work in FastAPI for resource cleanup?"),
    ("en", "What is the difference between async def and regular def path operations in FastAPI?"),
    ("en", "How do you configure CORSMiddleware and what is the restriction with allow_credentials?"),
    ("ar", "كيف نستخدم OAuth2PasswordBearer ورموز JWT للمصادقة في FastAPI؟"),
    ("ar", "كيف نختبر تطبيق FastAPI باستخدام TestClient و pytest؟"),
]


def main() -> None:
    retriever = HybridRetriever(load_reranker=True)
    generator = GeminiGenerator()
    outputs = []

    for idx, (lang, question) in enumerate(TEST_QUESTIONS, start=1):
        chunks = retriever.retrieve(question, top_k=5, mode="hybrid_rerank")
        answer = generator.generate(question, chunks, language=lang)
        outputs.append(
            {
                "index": idx,
                "language": lang,
                "question": question,
                "top_sources": [
                    {"doc_id": c.doc_id, "title": c.title, "section": c.section_heading}
                    for c in chunks
                ],
                "answer": answer,
            }
        )
        print(f"\n=== Q{idx} ({lang}) ===\n{question}\n--- Answer ---\n{answer}\n")

    out_path = EVAL_DIR / "default_5_questions_test.json"
    out_path.write_text(json.dumps(outputs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
