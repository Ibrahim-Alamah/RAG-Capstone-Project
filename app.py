"""
FastAPI Engineering Bilingual RAG System — Gradio Application (Hugging Face Spaces Ready).

Features:
- Full Arabic (RTL + Amiri font) and English (LTR) dynamic switching across ALL UI components.
- Simple PBKDF2-HMAC authenticated login/logout flow (demo & 3 test user accounts).
- Hybrid Search (ChromaDB Dense + BM25Okapi + Weighted RRF) + Multilingual Cross-Encoder Reranking.
- Strictly grounded Gemini answers with inline [Source N] citations and official links.
"""

from __future__ import annotations

import html
import os
import re
import threading
from functools import lru_cache
from typing import Any, List, Tuple

import gradio as gr
from dotenv import load_dotenv

from src.auth import verify_credentials
from src.config import BM25_CORPUS_PATH, CHROMA_DIR, TOP_K_FINAL
from src.generator import GeminiGenerator
from src.i18n import TRANSLATIONS
from src.ingest import run_ingestion
from src.retriever import HybridRetriever

load_dotenv()

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Amiri:ital,wght@0,400;0,700;1,400&family=Inter:wght@400;500;600;700&display=swap');

/* RTL Arabic Mode with Amiri Font */
body.lang-ar,
body.lang-ar .gradio-container,
body.lang-ar .gradio-container * {
    font-family: 'Amiri', serif !important;
}

body.lang-ar .gradio-container {
    direction: rtl !important;
    text-align: right !important;
}

/* Prevent unnecessary scrollbars caused by Amiri font line-height in Gradio blocks */
.gradio-container .prose,
.gradio-container .markdown,
.gradio-container .md,
.gradio-container .html-container,
.gradio-container .form,
.gradio-container .block,
.gradio-container .wrap,
.app-header,
.login-card,
.footer-bar {
    overflow: visible !important;
    max-height: none !important;
}

.gradio-container textarea,
.gradio-container input {
    scrollbar-width: none !important;
    -ms-overflow-style: none !important;
    resize: none !important;
}

.gradio-container textarea::-webkit-scrollbar,
.gradio-container input::-webkit-scrollbar,
.gradio-container .prose::-webkit-scrollbar,
.gradio-container .markdown::-webkit-scrollbar {
    display: none !important;
    width: 0 !important;
    height: 0 !important;
}

body.lang-ar .prose,
body.lang-ar .markdown,
body.lang-ar p,
body.lang-ar h1,
body.lang-ar h2,
body.lang-ar h3,
body.lang-ar label {
    line-height: 1.75 !important;
}

body.lang-ar textarea,
body.lang-ar input,
body.lang-ar .prose,
body.lang-ar .markdown,
body.lang-ar label,
body.lang-ar span,
body.lang-ar p,
body.lang-ar h1,
body.lang-ar h2,
body.lang-ar h3 {
    direction: rtl !important;
    text-align: right !important;
}

body.lang-ar code,
body.lang-ar pre {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
    direction: ltr !important;
    unicode-bidi: isolate !important;
}

/* LTR English Mode */
body.lang-en,
body.lang-en .gradio-container,
body.lang-en .gradio-container * {
    font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
}

body.lang-en .gradio-container {
    direction: ltr !important;
    text-align: left !important;
}

body.lang-en code,
body.lang-en pre {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
}

.app-header {
    padding: 1.25rem 1.5rem;
    border-radius: 14px;
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    color: #f8fafc !important;
    margin-bottom: 1rem;
}

.app-header h1,
.app-header p {
    color: #f8fafc !important;
    margin: 0.25rem 0;
}

.login-card {
    max-width: 520px;
    margin: 1.5rem auto !important;
    padding: 1.5rem !important;
    border-radius: 14px;
    border: 1px solid #cbd5e1;
}

.source-box {
    border-radius: 10px;
    padding: 0.75rem;
}

.source-snippet {
    direction: ltr !important;
    text-align: left !important;
    unicode-bidi: isolate !important;
    font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
    font-size: 0.92rem;
    line-height: 1.55 !important;
    padding: 0.55rem 0.85rem;
    margin-top: 0.35rem;
    border-left: 3px solid #3b82f6;
    background: rgba(148, 163, 184, 0.12);
    border-radius: 6px;
}

.footer-bar {
    text-align: center !important;
    opacity: 0.8;
    font-size: 0.9rem;
    margin-top: 1.25rem;
}
"""

DIRECTION_SWITCH_JS = """
(langChoice, userState, currentMode) => {
    const isAr = (langChoice === 'العربية' || langChoice === 'ar');
    document.documentElement.setAttribute('dir', isAr ? 'rtl' : 'ltr');
    document.documentElement.setAttribute('lang', isAr ? 'ar' : 'en');
    document.body.classList.remove('lang-ar', 'lang-en');
    document.body.classList.add(isAr ? 'lang-ar' : 'lang-en');
    return [langChoice, userState, currentMode];
}
"""

INIT_RTL_JS = """
() => {
    document.documentElement.setAttribute('dir', 'rtl');
    document.documentElement.setAttribute('lang', 'ar');
    document.body.classList.remove('lang-en');
    document.body.classList.add('lang-ar');
}
"""


def lang_code_from_label(label: str) -> str:
    return "ar" if label in ("العربية", "ar") else "en"


_RETRIEVER_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _init_retriever() -> HybridRetriever:
    if not CHROMA_DIR.exists() or not BM25_CORPUS_PATH.exists():
        run_ingestion(reset=False)
    return HybridRetriever(load_reranker=True)


def get_retriever() -> HybridRetriever:
    with _RETRIEVER_LOCK:
        return _init_retriever()


def get_generator() -> GeminiGenerator:
    return GeminiGenerator()


def render_header(lang: str) -> str:
    t = TRANSLATIONS[lang]
    return f"<div class='app-header'><h1>{t['app_title']}</h1><p>{t['app_subtitle']}</p></div>"


def render_user_badge(user: dict | None, lang: str) -> str:
    if not user:
        return ""
    t = TRANSLATIONS[lang]
    name = user["display_name_ar"] if lang == "ar" else user["display_name_en"]
    return t["logged_in_as"].format(name=name)


def _clean_snippet(raw_text: str, max_len: int = 320) -> str:
    """Clean markdown artifacts and truncate cleanly at a word boundary without broken syntax."""
    text = re.sub(r"\s+", " ", raw_text).strip()
    text = text.replace("`", "").replace("**", "").replace("__", "")
    if len(text) > max_len:
        cut = text[:max_len].rsplit(" ", 1)[0].rstrip(" ,;:-")
        text = f"{cut}..."
    return html.escape(text)


def format_sources_markdown(chunks, lang: str) -> str:
    t = TRANSLATIONS[lang]
    if not chunks:
        return t["no_results_msg"]
    cards = []
    for idx, ch in enumerate(chunks, start=1):
        snippet = _clean_snippet(ch.text, max_len=320)
        clean_section = ch.section_heading.replace("`", "")
        rerank_str = f"{ch.rerank_score:.4f}" if ch.rerank_score is not None else "N/A"
        cards.append(
            t["source_card_fmt"].format(
                idx=idx,
                title=ch.title,
                section=clean_section,
                url=ch.source_web_url,
                rerank=rerank_str,
                rrf=f"{ch.rrf_score:.4f}",
                snippet=snippet,
            )
        )
    return "\n\n---\n\n".join(cards)


def handle_login(
    username: str, password: str, lang_label: str
) -> Tuple[Any, ...]:
    lang = lang_code_from_label(lang_label)
    t = TRANSLATIONS[lang]
    user = verify_credentials(username, password)
    if not user:
        return (
            None,
            gr.update(visible=True),
            gr.update(visible=False),
            f"**{t['login_error']}**",
            "",
        )
    name = user["display_name_ar"] if lang == "ar" else user["display_name_en"]
    return (
        user,
        gr.update(visible=False),
        gr.update(visible=True),
        f"**{t['login_success'].format(name=name)}**",
        render_user_badge(user, lang),
    )


def handle_logout(lang_label: str) -> Tuple[Any, ...]:
    return (
        None,
        gr.update(visible=True),
        gr.update(visible=False),
        "",
        "",
        "",
        "",
        "",
        "",
        "",
    )


def handle_ask(
    question: str,
    mode: str,
    top_k: int,
    lang_label: str,
    user: dict | None,
) -> Tuple[str, str]:
    lang = lang_code_from_label(lang_label)
    t = TRANSLATIONS[lang]

    if not user:
        return t["login_error"], ""

    clean_q = (question or "").strip()
    if not clean_q:
        return t["empty_question_err"], ""

    retriever = get_retriever()
    chunks = retriever.retrieve(clean_q, top_k=int(top_k), mode=mode)
    if not chunks:
        return t["no_results_msg"], ""

    sources_md = format_sources_markdown(chunks, lang)
    try:
        generator = get_generator()
        answer = generator.generate(clean_q, chunks, language=lang)
    except Exception as exc:
        answer = t["api_error_msg"].format(err=str(exc))

    return answer, sources_md


def handle_language_change(
    lang_label: str, user: dict | None, current_mode: str
) -> Tuple[Any, ...]:
    lang = lang_code_from_label(lang_label)
    t = TRANSLATIONS[lang]
    ex = t["examples"]
    return (
        render_header(lang),
        f"### {t['login_heading']}",
        t["login_hint"],
        gr.update(label=t["username_label"], placeholder=t["username_placeholder"]),
        gr.update(label=t["password_label"], placeholder=t["password_placeholder"]),
        gr.update(value=t["login_btn"]),
        render_user_badge(user, lang),
        gr.update(value=t["logout_btn"]),
        gr.update(label=t["question_label"], placeholder=t["question_placeholder"]),
        gr.update(label=t["mode_label"], choices=t["mode_choices"], value=current_mode),
        gr.update(label=t["top_k_label"]),
        gr.update(value=t["ask_btn"]),
        gr.update(value=t["clear_btn"]),
        f"#### {t['examples_heading']}",
        gr.update(value=ex[0]),
        gr.update(value=ex[1]),
        gr.update(value=ex[2]),
        gr.update(value=ex[3]),
        gr.update(value=ex[4]),
        f"### {t['answer_label']}",
        f"### {t['sources_label']}",
        f"<div class='footer-bar'>{t['footer_note']}</div>",
    )


def build_app() -> gr.Blocks:
    default_lang = "ar"
    t = TRANSLATIONS[default_lang]

    with gr.Blocks(
        title="FastAPI RAG Assistant | مساعد FastAPI",
        css=CUSTOM_CSS,
        theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
    ) as demo:
        user_state = gr.State(value=None)

        with gr.Row():
            lang_selector = gr.Radio(
                choices=["العربية", "English"],
                value="العربية",
                label=t["lang_label"],
                interactive=True,
            )

        header_html = gr.HTML(value=render_header(default_lang))

        # --- Authentication Section ---
        with gr.Column(visible=True, elem_classes=["login-card"]) as login_group:
            login_title_md = gr.Markdown(f"### {t['login_heading']}")
            login_hint_md = gr.Markdown(t["login_hint"])
            username_tb = gr.Textbox(
                label=t["username_label"],
                placeholder=t["username_placeholder"],
            )
            password_tb = gr.Textbox(
                label=t["password_label"],
                placeholder=t["password_placeholder"],
                type="password",
            )
            login_btn = gr.Button(t["login_btn"], variant="primary")
            login_status_md = gr.Markdown("")

        # --- Main RAG Workspace (visible after authentication) ---
        with gr.Column(visible=False) as main_group:
            with gr.Row():
                user_badge_md = gr.Markdown("")
                logout_btn = gr.Button(t["logout_btn"], variant="secondary", scale=0)

            question_tb = gr.Textbox(
                label=t["question_label"],
                placeholder=t["question_placeholder"],
                lines=3,
            )

            with gr.Row():
                mode_dd = gr.Dropdown(
                    label=t["mode_label"],
                    choices=t["mode_choices"],
                    value="hybrid_rerank",
                )
                top_k_slider = gr.Slider(
                    label=t["top_k_label"],
                    minimum=1,
                    maximum=8,
                    step=1,
                    value=TOP_K_FINAL,
                )

            with gr.Row():
                ask_btn = gr.Button(t["ask_btn"], variant="primary")
                clear_btn = gr.Button(t["clear_btn"], variant="secondary")

            examples_heading_md = gr.Markdown(f"#### {t['examples_heading']}")
            ex_btns: List[gr.Button] = []
            with gr.Row():
                for q_text in t["examples"][:3]:
                    ex_btns.append(gr.Button(q_text, size="sm"))
            with gr.Row():
                for q_text in t["examples"][3:5]:
                    ex_btns.append(gr.Button(q_text, size="sm"))

            answer_heading_md = gr.Markdown(f"### {t['answer_label']}")
            answer_md = gr.Markdown(value="")

            sources_heading_md = gr.Markdown(f"### {t['sources_label']}")
            sources_md = gr.Markdown(value="", elem_classes=["source-box"])

        footer_html = gr.HTML(f"<div class='footer-bar'>{t['footer_note']}</div>")

        # --- Event Wiring ---
        demo.load(fn=None, inputs=None, outputs=None, js=INIT_RTL_JS)

        lang_selector.change(
            fn=handle_language_change,
            inputs=[lang_selector, user_state, mode_dd],
            outputs=[
                header_html,
                login_title_md,
                login_hint_md,
                username_tb,
                password_tb,
                login_btn,
                user_badge_md,
                logout_btn,
                question_tb,
                mode_dd,
                top_k_slider,
                ask_btn,
                clear_btn,
                examples_heading_md,
                ex_btns[0],
                ex_btns[1],
                ex_btns[2],
                ex_btns[3],
                ex_btns[4],
                answer_heading_md,
                sources_heading_md,
                footer_html,
            ],
            js=DIRECTION_SWITCH_JS,
        )

        login_btn.click(
            fn=handle_login,
            inputs=[username_tb, password_tb, lang_selector],
            outputs=[
                user_state,
                login_group,
                main_group,
                login_status_md,
                user_badge_md,
            ],
        )
        password_tb.submit(
            fn=handle_login,
            inputs=[username_tb, password_tb, lang_selector],
            outputs=[
                user_state,
                login_group,
                main_group,
                login_status_md,
                user_badge_md,
            ],
        )

        logout_btn.click(
            fn=handle_logout,
            inputs=[lang_selector],
            outputs=[
                user_state,
                login_group,
                main_group,
                login_status_md,
                user_badge_md,
                username_tb,
                password_tb,
                question_tb,
                answer_md,
                sources_md,
            ],
        )

        ask_btn.click(
            fn=handle_ask,
            inputs=[question_tb, mode_dd, top_k_slider, lang_selector, user_state],
            outputs=[answer_md, sources_md],
        )
        question_tb.submit(
            fn=handle_ask,
            inputs=[question_tb, mode_dd, top_k_slider, lang_selector, user_state],
            outputs=[answer_md, sources_md],
        )

        clear_btn.click(
            fn=lambda: ("", "", ""),
            inputs=[],
            outputs=[question_tb, answer_md, sources_md],
        )

        for idx, btn in enumerate(ex_btns):
            def _pick_example(lang_label: str, i: int = idx) -> str:
                lc = lang_code_from_label(lang_label)
                return TRANSLATIONS[lc]["examples"][i]

            btn.click(fn=_pick_example, inputs=[lang_selector], outputs=[question_tb])

    return demo


demo = build_app()

if __name__ == "__main__":
    # Ensure local Gradio self-check bypasses any system proxy on Windows
    os.environ["NO_PROXY"] = "localhost,127.0.0.1,0.0.0.0"
    default_host = (
        "0.0.0.0"
        if (os.getenv("SPACE_ID") or os.getenv("RAILWAY_ENVIRONMENT") or os.getenv("PORT"))
        else "127.0.0.1"
    )
    port = int(os.getenv("PORT", "7860"))
    print(f"[App] Starting Gradio server on {default_host}:{port} (models will load on first query)")
    demo.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", default_host),
        server_port=port,
        share=False,
    )
