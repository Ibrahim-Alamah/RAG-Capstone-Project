# User Interface & Multi-Account Testing Report

This report documents functional and usability verification across the application's authentication accounts, bilingual RTL/LTR switching, and grounded Q&A workflows.

## Test Accounts Provisioned (`src/auth.py`)
| Account | Username | Password | Role |
|---|---|---|---|
| Public Demo | `demo` | `fastapi2026` | Reviewer |
| Test User 1 | `tester1` | `testpass1` | Backend Engineer |
| Test User 2 | `tester2` | `testpass2` | Student |
| Test User 3 | `tester3` | `testpass3` | QA Reviewer |

## Verified Live Browser Test Sessions (`http://127.0.0.1:7860`)

| Test Case | Account Used | Language & Direction | Result | Evidence |
|---|---|---|---|---|
| **T1: Arabic Login & Font Check** | `demo` | Arabic (`dir="rtl"`, Amiri `.woff2` loaded) | **PASS** | `screenshots/01_login_ar_rtl.png` |
| **T2: Arabic Grounded Q&A** | `demo` | Arabic (`dir="rtl"`, Amiri) — `yield` dependencies query | **PASS** — Grounded answer with `[Source 1..5]` & official FastAPI links | `screenshots/02_qa_ar_rtl.png` |
| **T3: Dynamic Language Switch** | `tester1` | Arabic RTL → English LTR (`Inter` font) | **PASS** — Zero console/toast errors; all labels, buttons, examples & headers switched | Verified in Chrome DevTools |
| **T4: English Grounded Q&A** | `tester1` | English (`dir="ltr"`) — `CORSMiddleware` & `allow_credentials` query | **PASS** — Grounded answer with `[Source 1..4]` & clean section headings | `screenshots/03_qa_en_ltr.png` |
| **T5: Logout & Session Clear** | `tester1` | English (`dir="ltr"`) | **PASS** — Returned to login screen with cleared username/password fields | Verified in Chrome DevTools |

## Issue Discovered & Resolved During Testing
- **Bug Caught in Initial UI Test:** Toggling the language radio button raised `Parameter '0' is not a valid keyword argument` because `DIRECTION_SWITCH_JS` returned a scalar string instead of the 3-element array matching `inputs=[lang_selector, user_state, mode_dd]`.
- **Fix Applied:** Updated `DIRECTION_SWITCH_JS` to accept `(langChoice, userState, currentMode)` and return `[langChoice, userState, currentMode]`, stripped inline backticks from source section headings, and cleared login inputs on Sign Out. Re-verification passed with zero errors.
