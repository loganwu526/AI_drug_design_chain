"""JWT authentication, token revocation, and PBKDF2 password hashing."""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from typing import Any, Optional

from fastapi import Header, HTTPException

from backend.db.storage import (
    create_user_atomic,
    get_user_by_email,
    get_user_by_id,
    is_token_revoked,
    revoke_token_jti,
)

_DEV_FALLBACK_JWT_SECRET = "ag2-local-dev-jwt-secret-change-in-production"
_DEFAULT_TOKEN_EXPIRY_HOURS = 12.0
_MIN_PROD_SECRET_LEN = 32
_MIN_PASSWORD_LEN = 8
_MAX_PASSWORD_LEN = 128
_DUMMY_SALT = "00112233445566778899aabbccddeeff"

_LOGIN_FAIL_LOCK = threading.Lock()
_LOGIN_FAILURES: dict[str, tuple[int, float]] = {}  # email -> (count, locked_until_monotonic)
_MAX_LOGIN_FAILURES = 5
_LOCKOUT_SECONDS = 15 * 60.0


def _is_production_env() -> bool:
    return (
        bool(os.getenv("RAILWAY_ENVIRONMENT", "").strip())
        or os.getenv("RENDER", "").strip().lower() in {"1", "true", "yes"}
        or os.getenv("ALPHAGENOME_ENV", "").strip().lower() == "production"
    )


def _get_jwt_secret() -> bytes:
    secret = (os.getenv("JWT_SECRET_KEY") or "").strip()
    if _is_production_env():
        if len(secret) < _MIN_PROD_SECRET_LEN:
            raise RuntimeError(
                "JWT_SECRET_KEY must be set and at least 32 characters in production environments."
            )
        return secret.encode("utf-8")
    return (secret or _DEV_FALLBACK_JWT_SECRET).encode("utf-8")


def _get_token_expiry_hours() -> float:
    raw = os.getenv("JWT_EXPIRE_HOURS", str(_DEFAULT_TOKEN_EXPIRY_HOURS)).strip()
    try:
        hours = float(raw)
        return hours if hours > 0 else _DEFAULT_TOKEN_EXPIRY_HOURS
    except ValueError:
        return _DEFAULT_TOKEN_EXPIRY_HOURS


# Fail-fast at startup if deployed to production without a strong JWT secret.
if _is_production_env():
    _get_jwt_secret()


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def hash_password(password: str, salt: Optional[str] = None) -> tuple[str, str]:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256."""
    used_salt = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        used_salt.encode("utf-8"),
        120_000,
    )
    return dk.hex(), used_salt


def verify_password(password: str, stored_hash: str, salt: str) -> bool:
    """Verify a plaintext password against stored PBKDF2-HMAC-SHA256 hash."""
    computed_hash, _ = hash_password(password, salt=salt)
    return hmac.compare_digest(computed_hash, stored_hash)


def create_access_token(user: dict[str, Any]) -> str:
    """Create a signed HS256 JWT token with a unique ``jti`` claim."""
    now = datetime.now(timezone.utc)
    exp = now + timedelta(hours=_get_token_expiry_hours())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": user["user_id"],
        "email": user["email"],
        "display_name": user["display_name"],
        "role": user["role"],
        "jti": secrets.token_hex(16),
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(_get_jwt_secret(), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64url_encode(sig)}"


def decode_access_token(token: str, *, check_revocation: bool = True) -> dict[str, Any]:
    """Verify header alg, HMAC-SHA256 signature, expiry, and revocation status."""
    parts = token.strip().split(".")
    if len(parts) != 3:
        raise ValueError("Invalid token structure")
    header_b64, payload_b64, sig_b64 = parts

    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
    except Exception as exc:
        raise ValueError("Malformed token header") from exc

    if not isinstance(header, dict) or header.get("alg") != "HS256":
        raise ValueError("Unsupported or invalid JWT algorithm")

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(_get_jwt_secret(), signing_input, hashlib.sha256).digest()
    try:
        actual_sig = _b64url_decode(sig_b64)
    except Exception as exc:
        raise ValueError("Malformed token signature") from exc

    if not hmac.compare_digest(expected_sig, actual_sig):
        raise ValueError("Invalid token signature")

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        raise ValueError("Malformed token payload") from exc

    exp = int(payload.get("exp", 0))
    if datetime.now(timezone.utc).timestamp() > exp:
        raise ValueError("Token expired")

    jti = payload.get("jti")
    if check_revocation and jti and is_token_revoked(str(jti)):
        raise ValueError("Token has been revoked")

    return payload


def revoke_token(token: str) -> bool:
    """Revoke a valid Bearer JWT by persisting its ``jti`` until expiration."""
    raw = token.strip()
    if raw.lower().startswith("bearer "):
        raw = raw[7:].strip()
    if not raw:
        return False
    try:
        claims = decode_access_token(raw, check_revocation=False)
    except ValueError:
        return False

    jti = claims.get("jti")
    if not jti:
        return False
    exp_ts = int(claims.get("exp", 0))
    exp_iso = datetime.fromtimestamp(exp_ts, tz=timezone.utc).isoformat()
    revoke_token_jti(str(jti), exp_iso)
    return True


def clear_login_failures(email: Optional[str] = None) -> None:
    """Clear tracked failed login attempts (for a specific email or all accounts)."""
    with _LOGIN_FAIL_LOCK:
        if email is None:
            _LOGIN_FAILURES.clear()
        else:
            _LOGIN_FAILURES.pop(email.strip().lower(), None)


def _check_login_lockout(clean_email: str) -> None:
    now = time.monotonic()
    with _LOGIN_FAIL_LOCK:
        entry = _LOGIN_FAILURES.get(clean_email)
        if entry is None:
            return
        count, locked_until = entry
        if locked_until > now:
            remaining_min = max(1, int((locked_until - now + 59) // 60))
            raise ValueError(
                f"此帳號因連續登入失敗已暫時鎖定，請於 {remaining_min} 分鐘後重試 (Account temporarily locked)."
            )
        if count >= _MAX_LOGIN_FAILURES and locked_until <= now:
            _LOGIN_FAILURES.pop(clean_email, None)


def _record_login_failure(clean_email: str) -> None:
    now = time.monotonic()
    with _LOGIN_FAIL_LOCK:
        count, locked_until = _LOGIN_FAILURES.get(clean_email, (0, 0.0))
        if locked_until and locked_until <= now:
            count = 0
            locked_until = 0.0
        count += 1
        if count >= _MAX_LOGIN_FAILURES:
            locked_until = now + _LOCKOUT_SECONDS
        _LOGIN_FAILURES[clean_email] = (count, locked_until)


def register_user(email: str, password: str, display_name: str) -> dict[str, Any]:
    """Atomically register a new user account and issue an access token."""
    clean_email = email.strip().lower()
    if "@" not in clean_email or len(clean_email) < 5:
        raise ValueError("請輸入有效的電子郵件地址 (Valid email required).")
    if len(password) < _MIN_PASSWORD_LEN:
        raise ValueError(
            f"密碼長度至少需 {_MIN_PASSWORD_LEN} 個字元 (Password must be at least {_MIN_PASSWORD_LEN} characters)."
        )
    if len(password) > _MAX_PASSWORD_LEN:
        raise ValueError(
            f"密碼長度不可超過 {_MAX_PASSWORD_LEN} 個字元 (Password must be at most {_MAX_PASSWORD_LEN} characters)."
        )
    clean_name = display_name.strip() or clean_email.split("@")[0]

    admin_email = os.getenv("ADMIN_EMAIL", "").strip().lower()
    pw_hash, salt = hash_password(password)
    user = create_user_atomic(
        email=clean_email,
        display_name=clean_name,
        password_hash=pw_hash,
        salt=salt,
        admin_email=admin_email,
    )
    token = create_access_token(user)
    return {"access_token": token, "token_type": "bearer", "user": user}


def authenticate_user(email: str, password: str) -> dict[str, Any]:
    """Authenticate an existing user with constant-time hashing and brute-force lockout."""
    clean_email = email.strip().lower()
    if len(password) > _MAX_PASSWORD_LEN:
        raise ValueError("帳號或密碼錯誤 (Invalid email or password).")

    _check_login_lockout(clean_email)

    record = get_user_by_email(clean_email)
    if record is None:
        # Constant-time defense against email enumeration timing oracle
        hash_password(password, salt=_DUMMY_SALT)
        _record_login_failure(clean_email)
        raise ValueError("帳號或密碼錯誤 (Invalid email or password).")

    if not verify_password(password, record["password_hash"], record["salt"]):
        _record_login_failure(clean_email)
        raise ValueError("帳號或密碼錯誤 (Invalid email or password).")

    clear_login_failures(clean_email)
    user = {
        "user_id": record["user_id"],
        "email": record["email"],
        "display_name": record["display_name"],
        "role": record["role"],
        "created_at": record["created_at"],
    }
    token = create_access_token(user)
    return {"access_token": token, "token_type": "bearer", "user": user}


def get_optional_current_user(
    authorization: Optional[str] = Header(default=None),
) -> Optional[dict[str, Any]]:
    """FastAPI dependency returning authenticated user dict if valid Bearer JWT provided."""
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    try:
        claims = decode_access_token(token.strip())
    except Exception:
        return None
    user = get_user_by_id(str(claims.get("sub", "")))
    return user


def require_current_user(
    authorization: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """FastAPI dependency requiring a valid authenticated user."""
    user = get_optional_current_user(authorization)
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="需要登入研究員帳號才能存取此功能 (Authentication required).",
        )
    return user


def require_admin_user(
    authorization: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """FastAPI dependency requiring an admin user."""
    user = require_current_user(authorization)
    if user.get("role") != "admin":
        raise HTTPException(
            status_code=403,
            detail="僅管理員帳號可檢視系統用量與配額儀表板 (Admin role required).",
        )
    return user
