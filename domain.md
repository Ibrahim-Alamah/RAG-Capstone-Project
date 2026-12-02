# Domain Specification: FastAPI Backend Engineering Knowledge Base

## 1. Selected Domain
**Domain:** Technical / Backend Software Engineering — **FastAPI Framework (Python)**  
**System Languages:** Bilingual **Arabic (العربية — RTL, Amiri font)** and **English (LTR)**

FastAPI is one of the most widely adopted modern Python web frameworks for building high-performance, production-grade REST APIs and microservices using standard Python type hints, Starlette (ASGI), and Pydantic data validation.

---

## 2. Scope of the Knowledge Base
This knowledge base is designed to answer practical, conceptual, and architectural engineering questions covering the end-to-end lifecycle of building, securing, testing, and deploying FastAPI backend services.

### Topics Covered
1. **Core Fundamentals:** Application instantiation, ASGI servers, OpenAPI/Swagger UI generation, path operations (`@app.get`, `@app.post`, etc.).
2. **Request Handling & Validation:** Path parameters, `Enum` predefined values, query parameters, defaults/optional values, request bodies with Pydantic `BaseModel`.
3. **Response & Error Handling:** `response_model`, return type annotations, filtering sensitive output fields, `HTTPException`, custom exception handlers, and overriding default validation errors.
4. **Dependency Injection System:** `Depends`, sub-dependencies, classes/functions as dependencies, and resource lifecycle management using `dependencies with yield` (try/finally cleanup, database sessions).
5. **Security & Authentication:** `OAuth2PasswordBearer`, password hashing, JWT Bearer tokens (`PyJWT` / token signing & verification), and Cross-Origin Resource Sharing (`CORSMiddleware`).
6. **Application Architecture:** HTTP Middleware (`@app.middleware("http")`), structuring larger multi-file applications with `APIRouter`, and Lifespan events (`@asynccontextmanager`).
7. **Data Persistence:** Integrating SQL relational databases using `SQLModel`, sessions, engine configuration, and CRUD endpoints.
8. **Async, Background Tasks & Real-Time:** `async def` vs `def`, concurrency vs parallelism, threadpool execution, `BackgroundTasks`, and WebSockets.
9. **Quality, Testing & Production Deployment:** Testing with Starlette/FastAPI `TestClient` (`pytest`), and production deployment concepts (HTTPS/TLS termination, process managers, Uvicorn workers, replication, memory, and startup behavior).

### Out-of-Scope Topics
- Unrelated frameworks (e.g., Django, Flask, Express.js) unless explicitly referenced in FastAPI's official documentation.
- Third-party cloud vendor billing or proprietary infrastructure guides not present in the curated corpus.
- General Python programming tutorials outside FastAPI's documented patterns.

---

## 3. Document Corpus Inventory (20 Authentic Open-Source Documents)
All **20 documents** are authentic, unmodified official FastAPI documentation pages fetched directly from the official open-source repository [`fastapi/fastapi`](https://github.com/fastapi/fastapi) (MIT License) using [`scripts/download_docs.py`](scripts/download_docs.py). Exact SHA-256 checksums and source URLs are recorded in [`data/manifest.json`](data/manifest.json).

- **Total Documents:** 20 Markdown documents
- **Total Word Count:** 31,336 words
- **Total Size:** 212,565 bytes (~207.6 KB)
- **License:** MIT License

| # | Document ID | File | Category | Words | Official Source URL |
|---|---|---|---|---:|---|
| 1 | `doc_01_first_steps` | `01_first_steps.md` | Core Fundamentals | 1,784 | https://fastapi.tiangolo.com/tutorial/first-steps/ |
| 2 | `doc_02_path_params` | `02_path_params.md` | Request Handling | 1,231 | https://fastapi.tiangolo.com/tutorial/path-params/ |
| 3 | `doc_03_query_params` | `03_query_params.md` | Request Handling | 703 | https://fastapi.tiangolo.com/tutorial/query-params/ |
| 4 | `doc_04_request_body` | `04_request_body.md` | Request Handling | 1,004 | https://fastapi.tiangolo.com/tutorial/body/ |
| 5 | `doc_05_response_model` | `05_response_model.md` | Response & Validation | 2,386 | https://fastapi.tiangolo.com/tutorial/response-model/ |
| 6 | `doc_06_handling_errors` | `06_handling_errors.md` | Response & Validation | 1,304 | https://fastapi.tiangolo.com/tutorial/handling-errors/ |
| 7 | `doc_07_dependencies` | `07_dependencies.md` | Dependency Injection | 1,411 | https://fastapi.tiangolo.com/tutorial/dependencies/ |
| 8 | `doc_08_dependencies_yield` | `08_dependencies_yield.md` | Dependency Injection | 1,767 | https://fastapi.tiangolo.com/tutorial/dependencies/dependencies-with-yield/ |
| 9 | `doc_09_security_intro` | `09_security_intro.md` | Security & Authentication | 1,337 | https://fastapi.tiangolo.com/tutorial/security/first-steps/ |
| 10 | `doc_10_security_oauth2_jwt` | `10_security_oauth2_jwt.md` | Security & Authentication | 1,660 | https://fastapi.tiangolo.com/tutorial/security/oauth2-jwt/ |
| 11 | `doc_11_middleware` | `11_middleware.md` | Application Architecture | 549 | https://fastapi.tiangolo.com/tutorial/middleware/ |
| 12 | `doc_12_cors` | `12_cors.md` | Security & Authentication | 730 | https://fastapi.tiangolo.com/tutorial/cors/ |
| 13 | `doc_13_sql_databases` | `13_sql_databases.md` | Data Persistence | 2,310 | https://fastapi.tiangolo.com/tutorial/sql-databases/ |
| 14 | `doc_14_bigger_applications` | `14_bigger_applications.md` | Application Architecture | 2,847 | https://fastapi.tiangolo.com/tutorial/bigger-applications/ |
| 15 | `doc_15_background_tasks` | `15_background_tasks.md` | Async & Background Processing | 706 | https://fastapi.tiangolo.com/tutorial/background-tasks/ |
| 16 | `doc_16_testing` | `16_testing.md` | Quality & Testing | 800 | https://fastapi.tiangolo.com/tutorial/testing/ |
| 17 | `doc_17_async` | `17_async.md` | Async & Background Processing | 3,741 | https://fastapi.tiangolo.com/async/ |
| 18 | `doc_18_websockets` | `18_websockets.md` | Advanced Features | 725 | https://fastapi.tiangolo.com/advanced/websockets/ |
| 19 | `doc_19_events_lifespan` | `19_events_lifespan.md` | Application Architecture | 1,237 | https://fastapi.tiangolo.com/advanced/events/ |
| 20 | `doc_20_deployment_concepts` | `20_deployment_concepts.md` | Deployment & Production | 3,104 | https://fastapi.tiangolo.com/deployment/concepts/ |

---

## 4. Suitability for RAG
1. **Authoritative & Verifiable:** Every fact in the corpus comes directly from FastAPI's official documentation, eliminating hallucinated or low-quality web scrapes.
2. **Structured Markdown:** Clear heading hierarchy (`#`, `##`, `###`) allows section-aware chunking that preserves technical context and metadata.
3. **Bilingual Query Support:** Using multilingual dense embeddings (`intfloat/multilingual-e5-small`), multilingual Cross-Encoder reranking (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`), and Gemini generation enables developers to ask questions in **either Arabic or English** and receive accurate, source-grounded answers in their chosen language.
