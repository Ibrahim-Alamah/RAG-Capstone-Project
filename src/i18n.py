"""
Full Bilingual Localization (Arabic RTL + Amiri / English LTR) for the Gradio UI.
Every visible UI element switches dynamically when the user toggles the language.
"""

from __future__ import annotations

TRANSLATIONS = {
    "ar": {
        "dir": "rtl",
        "lang_label": "اللغة / Language",
        "app_title": "مساعد هندسة FastAPI الذكي (نظام RAG)",
        "app_subtitle": (
            "نظام متكامل للتوليد المعزز بالاسترجاع (Hybrid Search + Cross-Encoder Reranking + Gemini) "
            "مبني على 20 وثيقة رسمية من توثيق FastAPI."
        ),
        "login_heading": "تسجيل الدخول إلى النظام",
        "login_hint": (
            "للتجربة العامة يمكنك استخدام الحساب التجريبي: اسم المستخدم `demo` وكلمة المرور `fastapi2026` "
            "(أو حسابات الاختبار `tester1` / `testpass1`)."
        ),
        "username_label": "اسم المستخدم",
        "username_placeholder": "أدخل اسم المستخدم (مثلاً: demo)",
        "password_label": "كلمة المرور",
        "password_placeholder": "أدخل كلمة المرور",
        "login_btn": "تسجيل الدخول",
        "logout_btn": "تسجيل الخروج",
        "login_error": "اسم المستخدم أو كلمة المرور غير صحيحة. يرجى المحاولة مرة أخرى.",
        "login_success": "مرحباً بك، {name}! يمكنك الآن طرح أسئلتك حول FastAPI.",
        "logged_in_as": "مسجّل الدخول باسم: **{name}**",
        "question_label": "اطرح سؤالك حول FastAPI",
        "question_placeholder": "مثال: كيف تعمل Dependencies مع yield في FastAPI؟ أو كيف نفعّل CORS؟",
        "ask_btn": "استرجاع وتوليد الإجابة",
        "clear_btn": "مسح",
        "examples_heading": "أمثلة لأسئلة سريعة",
        "examples": [
            "كيف تعمل التبعيات باستخدام yield في FastAPI لتنظيف الموارد؟",
            "ما الفرق بين استخدام async def و def العادية في مسارات FastAPI؟",
            "كيف نُعد CORS باستخدام CORSMiddleware وما القيود المتعلقة بـ allow_credentials؟",
            "كيف نستخدم OAuth2PasswordBearer ورموز JWT للمصادقة في FastAPI؟",
            "كيف نختبر تطبيق FastAPI باستخدام TestClient و pytest؟",
        ],
        "answer_label": "الإجابة الموثّقة بالمصادر",
        "sources_label": "المصادر المسترجَعة (بعد البحث الهجين وإعادة الترتيب)",
        "empty_question_err": "يرجى كتابة سؤال أولاً.",
        "no_results_msg": "لم يتم العثور على مقاطع مطابقة في قاعدة المعرفة.",
        "api_error_msg": "تعذر الاتصال بنموذج Gemini. يرجى التحقق من إعداد GEMINI_API_KEY. التفاصيل: {err}",
        "top_k_label": "عدد المقاطع المسترجَعة (Top-K)",
        "mode_label": "وضع الاسترجاع",
        "mode_choices": [
            ("بحث هجين + إعادة ترتيب (الأفضل)", "hybrid_rerank"),
            ("بحث هجين فقط (Dense + BM25)", "hybrid"),
            ("بحث دلالي فقط (Dense)", "dense"),
            ("بحث معجمي فقط (BM25)", "bm25"),
        ],
        "footer_note": (
            "المشروع الختامي للأسبوع الثالث — برنامج LLM4Yemen (المسار B) | "
            "قاعدة المعرفة: 20 وثيقة رسمية من FastAPI (رخصة MIT)."
        ),
        "source_card_fmt": (
            "**[Source {idx}] {title}** — `{section}`  \n"
            "الرابط الرسمي: [{url}]({url})  \n"
            "درجة إعادة الترتيب: `{rerank}` | درجة RRF: `{rrf}`  \n"
            "> {snippet}"
        ),
    },
    "en": {
        "dir": "ltr",
        "lang_label": "Language / اللغة",
        "app_title": "FastAPI Engineering Assistant (RAG System)",
        "app_subtitle": (
            "Production Retrieval-Augmented Generation system (Hybrid Search + Cross-Encoder Reranking + Gemini) "
            "grounded in 20 official FastAPI documentation files."
        ),
        "login_heading": "Sign In to the System",
        "login_hint": (
            "For public evaluation, use demo credentials: username `demo` and password `fastapi2026` "
            "(or test accounts `tester1` / `testpass1`)."
        ),
        "username_label": "Username",
        "username_placeholder": "Enter username (e.g., demo)",
        "password_label": "Password",
        "password_placeholder": "Enter password",
        "login_btn": "Sign In",
        "logout_btn": "Sign Out",
        "login_error": "Invalid username or password. Please try again.",
        "login_success": "Welcome, {name}! You can now ask questions about FastAPI.",
        "logged_in_as": "Signed in as: **{name}**",
        "question_label": "Ask a Question about FastAPI",
        "question_placeholder": "Example: How do dependencies with yield work in FastAPI? Or how to configure CORS?",
        "ask_btn": "Retrieve & Generate Answer",
        "clear_btn": "Clear",
        "examples_heading": "Quick Example Questions",
        "examples": [
            "How do dependencies with yield work in FastAPI for resource cleanup?",
            "What is the difference between async def and regular def path operations in FastAPI?",
            "How do you configure CORSMiddleware and what is the restriction with allow_credentials?",
            "How does OAuth2PasswordBearer with JWT Bearer tokens work in FastAPI?",
            "How do you write automated tests for FastAPI using TestClient and pytest?",
        ],
        "answer_label": "Grounded Answer with Citations",
        "sources_label": "Retrieved Sources (After Hybrid Search & Reranking)",
        "empty_question_err": "Please enter a question first.",
        "no_results_msg": "No matching passages were found in the knowledge base.",
        "api_error_msg": "Could not reach Gemini API. Please check GEMINI_API_KEY configuration. Details: {err}",
        "top_k_label": "Number of Retrieved Passages (Top-K)",
        "mode_label": "Retrieval Mode",
        "mode_choices": [
            ("Hybrid + Reranking (Best)", "hybrid_rerank"),
            ("Hybrid Only (Dense + BM25)", "hybrid"),
            ("Dense Semantic Only", "dense"),
            ("Sparse BM25 Only", "bm25"),
        ],
        "footer_note": (
            "Week 3 Capstone Project — LLM4Yemen Program (Track B) | "
            "Knowledge Base: 20 Official FastAPI Docs (MIT License)."
        ),
        "source_card_fmt": (
            "**[Source {idx}] {title}** — `{section}`  \n"
            "Official Link: [{url}]({url})  \n"
            "Rerank Score: `{rerank}` | RRF Score: `{rrf}`  \n"
            "> {snippet}"
        ),
    },
}
