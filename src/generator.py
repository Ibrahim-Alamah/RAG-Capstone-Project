"""
Grounded Answer Generation using Google Gemini (`google-genai` SDK).

Features:
- Explicit HTTP timeout (30s) configured via `types.HttpOptions`.
- Bounded exponential-backoff retry (max 3 attempts) ONLY for transient errors
  (HTTP 429 rate limits, 503 service unavailable, 504 gateway timeout, network timeouts).
- Immediate fail-fast on permanent client errors (400/401/403/404) to prevent wasted calls.
- Safe logging that never exposes GEMINI_API_KEY or credentials.
- Strictly grounded bilingual prompting (Arabic / English) with inline [Source N] citations.
"""

from __future__ import annotations

import logging
import os
import time
from typing import List

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from src.config import GEMINI_API_KEY, GEMINI_MODEL_NAME
from src.retriever import RetrievedChunk

logger = logging.getLogger(__name__)

TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}
DEFAULT_TIMEOUT_MS = 30_000
MAX_RETRIES = 3
BASE_BACKOFF_SECONDS = 1.5


class GeminiGenerationError(RuntimeError):
    """User-safe generation error raised after retries or on permanent API failure."""


def build_context_block(chunks: List[RetrievedChunk]) -> str:
    """Format retrieved chunks with numbered source headers for grounded prompting."""
    parts = []
    for idx, chunk in enumerate(chunks, start=1):
        parts.append(
            f"[Source {idx}] Title: {chunk.title} | Section: {chunk.section_heading} | URL: {chunk.source_web_url}\n"
            f"{chunk.text}"
        )
    return "\n\n---\n\n".join(parts)


def _is_transient_error(exc: Exception) -> bool:
    """Determine whether an exception is transient (safe to retry) vs permanent."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in TRANSIENT_HTTP_CODES:
            return True
        msg = str(exc).lower()
        return any(
            token in msg
            for token in ("429", "resource_exhausted", "rate limit", "503", "unavailable", "timeout", "deadline")
        )
    msg = str(exc).lower()
    return any(token in msg for token in ("timed out", "timeout", "temporarily unavailable", "connection reset"))


class GeminiGenerator:
    """Wrapper around Google Gemini API for strictly grounded bilingual RAG generation."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        max_retries: int = MAX_RETRIES,
        base_backoff_s: float = BASE_BACKOFF_SECONDS,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or GEMINI_API_KEY
        self.model_name = model_name or os.getenv("GEMINI_MODEL") or GEMINI_MODEL_NAME
        self.timeout_ms = timeout_ms
        self.max_retries = max(1, int(max_retries))
        self.base_backoff_s = float(base_backoff_s)

        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Please configure it in .env or Railway Variables."
            )

        self.client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=self.timeout_ms),
        )

    def generate(
        self,
        question: str,
        chunks: List[RetrievedChunk],
        language: str = "en",
    ) -> str:
        """Generate a strictly grounded answer with inline citations and bounded retries."""
        if not chunks:
            raise ValueError("Cannot invoke Gemini generation without retrieved context chunks.")

        context_block = build_context_block(chunks)

        if language == "ar":
            system_instruction = (
                "أنت مساعد هندسي متخصص في إطار العمل FastAPI. "
                "أجب عن سؤال المستخدم بدقة واعتماداً فقط على المقاطع المرجعية المقدمة في السياق. "
                "قواعد صارمة:\n"
                "1. أجب باللغة العربية الفصحى التقنية الواضحة مع الحفاظ على المصطلحات البرمجية وأسماء الدوال والأكواد بالإنجليزية كما وردت.\n"
                "2. لا تضف أي معلومات أو افتراضات غير موجودة صراحة في السياق المسترجَع.\n"
                "3. أشر إلى المصادر داخل الإجابة باستخدام الصيغة [Source 1] أو [Source 2] حسب أرقام المصادر في السياق.\n"
                "4. إذا لم يحتوِ السياق على إجابة كافية للسؤال، قل بوضوح إن الوثائق المتاحة لا تحتوي على هذه المعلومة."
            )
            user_prompt = (
                f"السياق المسترجَع من وثائق FastAPI الرسمية:\n\n{context_block}\n\n"
                f"سؤال المستخدم:\n{question}\n\n"
                "الإجابة الموثّقة بالمصادر:"
            )
        else:
            system_instruction = (
                "You are a technical assistant specialized in the FastAPI Python framework. "
                "Answer the user's question accurately using ONLY the provided reference context. "
                "Strict rules:\n"
                "1. Respond in clear, concise technical English.\n"
                "2. Do NOT add facts, assumptions, or details that are not explicitly supported by the retrieved context.\n"
                "3. Cite supporting sources inline using [Source 1], [Source 2], etc.\n"
                "4. If the retrieved context does not contain enough information to answer the question, "
                "explicitly state that the available documentation does not cover this."
            )
            user_prompt = (
                f"Retrieved context from official FastAPI documentation:\n\n{context_block}\n\n"
                f"User Question:\n{question}\n\n"
                "Grounded Answer with Citations:"
            )

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.1,
                        top_p=0.9,
                        max_output_tokens=1024,
                    ),
                )
                return (response.text or "").strip()
            except Exception as exc:
                last_exc = exc
                transient = _is_transient_error(exc)
                status_code = getattr(exc, "code", None)
                logger.warning(
                    "Gemini call failed (attempt %d/%d, model=%s, transient=%s, status=%s, type=%s)",
                    attempt,
                    self.max_retries,
                    self.model_name,
                    transient,
                    status_code,
                    type(exc).__name__,
                )
                if not transient or attempt == self.max_retries:
                    break
                sleep_s = self.base_backoff_s * (2 ** (attempt - 1))
                time.sleep(sleep_s)

        if _is_transient_error(last_exc) if last_exc else False:
            raise GeminiGenerationError(
                "Gemini API is temporarily busy or timed out after retries. Please try again shortly."
            ) from last_exc
        raise GeminiGenerationError(
            f"Gemini API request failed ({type(last_exc).__name__}). Verify model configuration and API key."
        ) from last_exc
