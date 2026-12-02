"""
Grounded Answer Generation using Google Gemini (`google-genai` SDK).

Strictly instructs the LLM to:
- Answer ONLY using the retrieved FastAPI documentation context.
- Respond in the user's selected language (Arabic or English).
- Cite exact sources using [Source N] tags.
- Explicitly abstain if the context does not contain the answer.
"""

from __future__ import annotations

import os
from typing import List

from google import genai
from google.genai import types

from src.config import GEMINI_API_KEY, GEMINI_MODEL_NAME
from src.retriever import RetrievedChunk


def build_context_block(chunks: List[RetrievedChunk]) -> str:
    """Format retrieved chunks with numbered source headers for grounded prompting."""
    parts = []
    for idx, chunk in enumerate(chunks, start=1):
        parts.append(
            f"[Source {idx}] Title: {chunk.title} | Section: {chunk.section_heading} | URL: {chunk.source_web_url}\n"
            f"{chunk.text}"
        )
    return "\n\n---\n\n".join(parts)


class GeminiGenerator:
    """Wrapper around Google Gemini API for strictly grounded bilingual RAG generation."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or GEMINI_API_KEY
        self.model_name = model_name or os.getenv("GEMINI_MODEL") or GEMINI_MODEL_NAME
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Please set it in .env or Hugging Face Space Secrets."
            )
        self.client = genai.Client(api_key=self.api_key)

    def generate(
        self,
        question: str,
        chunks: List[RetrievedChunk],
        language: str = "en",
    ) -> str:
        """Generate a strictly grounded answer with inline citations."""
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
