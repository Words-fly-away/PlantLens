"""PlantLens 安全鉴权模块（bcrypt 密码哈希 + 2 小时 HS256 JWT，零外部 JWT 依赖）。"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any

try:
    import bcrypt  # type: ignore
except ImportError:  # pragma: no cover
    bcrypt = None

JWT_SECRET = os.environ.get("PLANTLENS_JWT_SECRET", "plantlens-coursework-jwt-secret-2026")
JWT_EXPIRE_SECONDS = int(os.environ.get("PLANTLENS_JWT_TTL", "7200"))  # 2 小时


def hash_password(password: str) -> str:
    raw = password.encode("utf-8")
    if bcrypt is not None:
        return "bcrypt$" + bcrypt.hashpw(raw, bcrypt.gensalt(rounds=10)).decode("ascii")
    salt = secrets.token_hex(16)
    dk = hashlib.scrypt(raw, salt=salt.encode("ascii"), n=16384, r=8, p=1).hex()
    return f"scrypt${salt}${dk}"


def verify_password(password: str, stored: str) -> bool:
    raw = password.encode("utf-8")
    if stored.startswith("bcrypt$") and bcrypt is not None:
        try:
            return bcrypt.checkpw(raw, stored[7:].encode("ascii"))
        except Exception:  # noqa: BLE001
            return False
    if stored.startswith("scrypt$"):
        parts = stored.split("$")
        if len(parts) != 3:
            return False
        _, salt, expected = parts
        dk = hashlib.scrypt(raw, salt=salt.encode("ascii"), n=16384, r=8, p=1).hex()
        return hmac.compare_digest(dk, expected)
    return False


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


def create_token(username: str, role: str, ttl: int = JWT_EXPIRE_SECONDS) -> str:
    now = int(time.time())
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    payload = _b64url_encode(
        json.dumps({"sub": username, "role": role, "iat": now, "exp": now + ttl}, separators=(",", ":")).encode("utf-8")
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = hmac.new(JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header}.{payload}.{_b64url_encode(sig)}"


def decode_token(token: str) -> dict[str, Any] | None:
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest()
        if not hmac.compare_digest(expected_sig, _b64url_decode(sig_b64)):
            return None
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload
    except Exception:  # noqa: BLE001
        return None
