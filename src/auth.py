"""
PBKDF2-HMAC-SHA256 authentication module for the Gradio UI.

Security design:
- Stores ONLY pre-computed PBKDF2-HMAC-SHA256 (100,000 iterations) hex digests in code;
  zero plaintext passwords exist in the repository.
- Supports optional runtime password overrides via environment variables
  (DEMO_PASSWORD, TESTER1_PASSWORD, TESTER2_PASSWORD, TESTER3_PASSWORD).
- Uses constant-time `hmac.compare_digest` verification.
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


def _resolve_hash(env_var: str, default_hash: str) -> str:
    override = os.getenv(env_var)
    if override:
        return _hash_password(override)
    return default_hash


# Pre-computed PBKDF2-HMAC-SHA256 hashes (no plaintext passwords stored in source)
USERS: Dict[str, dict] = {
    "demo": {
        "display_name_en": "Demo Reviewer",
        "display_name_ar": "مستخدم تجريبي",
        "role": "reviewer",
        "password_hash": _resolve_hash(
            "DEMO_PASSWORD",
            "0c8998c8aaf1af5aac57817f5390c75c5b74fe47b240247c6c80b6b1fa248d00",
        ),
    },
    "tester1": {
        "display_name_en": "Test User 1",
        "display_name_ar": "المستخدم التجريبي 1",
        "role": "tester",
        "password_hash": _resolve_hash(
            "TESTER1_PASSWORD",
            "c4f50914d38be36930b676ec0f2a12fccabf563730d0672ca45e93d4fb31058f",
        ),
    },
    "tester2": {
        "display_name_en": "Test User 2",
        "display_name_ar": "المستخدم التجريبي 2",
        "role": "tester",
        "password_hash": _resolve_hash(
            "TESTER2_PASSWORD",
            "4a645764830b4ad93d5e25f37b21db192640b26ebdc5111a6c95942ab926e93d",
        ),
    },
    "tester3": {
        "display_name_en": "Test User 3",
        "display_name_ar": "المستخدم التجريبي 3",
        "role": "tester",
        "password_hash": _resolve_hash(
            "TESTER3_PASSWORD",
            "1f8d599f001a5922444bf32ec5200f55d72244f59da7a3e270940c7cd2a37931",
        ),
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
