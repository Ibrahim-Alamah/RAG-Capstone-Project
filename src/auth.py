"""
Simple, secure PBKDF2-HMAC-SHA256 authentication module for the Gradio UI.

Provides 3 demo/reviewer accounts for testing and public demo access,
with zero plaintext password storage in memory comparisons.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from typing import Dict, Optional

AUTH_SALT = os.getenv("APP_AUTH_SALT", "fastapi-rag-capstone-2026").encode("utf-8")


def _hash_password(password: str) -> str:
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), AUTH_SALT, 100_000)
    return dk.hex()


# Demo / test user accounts (username -> metadata + PBKDF2 password hash)
USERS: Dict[str, dict] = {
    "demo": {
        "display_name_en": "Demo Reviewer",
        "display_name_ar": "مستخدم تجريبي",
        "role": "reviewer",
        "password_hash": _hash_password("fastapi2026"),
    },
    "tester1": {
        "display_name_en": "Test User 1 (Backend Engineer)",
        "display_name_ar": "المستخدم التجريبي 1 (مهندس خادم)",
        "role": "tester",
        "password_hash": _hash_password("testpass1"),
    },
    "tester2": {
        "display_name_en": "Test User 2 (Student)",
        "display_name_ar": "المستخدم التجريبي 2 (طالب)",
        "role": "tester",
        "password_hash": _hash_password("testpass2"),
    },
    "tester3": {
        "display_name_en": "Test User 3 (QA Reviewer)",
        "display_name_ar": "المستخدم التجريبي 3 (مراجع جودة)",
        "role": "tester",
        "password_hash": _hash_password("testpass3"),
    },
}


def verify_credentials(username: str, password: str) -> Optional[dict]:
    """Verify username and password using constant-time HMAC comparison."""
    clean_user = (username or "").strip().lower()
    if clean_user not in USERS or not password:
        return None
    user_record = USERS[clean_user]
    candidate_hash = _hash_password(password)
    if hmac.compare_digest(candidate_hash, user_record["password_hash"]):
        return {
            "username": clean_user,
            "display_name_en": user_record["display_name_en"],
            "display_name_ar": user_record["display_name_ar"],
            "role": user_record["role"],
        }
    return None
