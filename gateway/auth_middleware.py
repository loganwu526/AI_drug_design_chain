"""Zero-Trust HS256 JWT SSO ForwardAuth Middleware for AI Drug Design Chain."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import threading
import time
import uuid
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field

app = FastAPI(
    title="AI Drug Design Chain SSO Auth Middleware",
    version="1.0.0",
    description="Synchronous HS256 JWT issuer and Traefik v3 ForwardAuth verifier.",
)

_REVOKED_LOCK = threading.Lock()
_REVOKED_JTIS: dict[str, int] = {}


def _get_jwt_secret() -> str:
    return os.getenv("CHAIN_JWT_SECRET", "dev-chain-internal-hs256-secret-change-in-prod")


def _is_dev_mode() -> bool:
    return os.getenv("CHAIN_AUTH_DEV_MODE", "true").strip().lower() in {"1", "true", "yes", "on"}


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def _prune_revoked_locked(now: int) -> None:
    expired = [jti for jti, exp in _REVOKED_JTIS.items() if exp <= now]
    for jti in expired:
        _REVOKED_JTIS.pop(jti, None)


def issue_hs256_jwt(
    user_id: str,
    role: str = "researcher",
    ttl_seconds: int = 3600,
) -> tuple[str, dict[str, Any]]:
    """Sign a compact HS256 JWT using Python stdlib hmac + hashlib + base64."""
    now = int(time.time())
    exp = now + max(60, int(ttl_seconds))
    jti = uuid.uuid4().hex
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": user_id,
        "role": role,
        "iat": now,
        "exp": exp,
        "jti": jti,
        "iss": "ai-drug-design-chain-gateway",
    }
    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(_get_jwt_secret().encode("utf-8"), signing_input, hashlib.sha256).digest()
    token = f"{header_b64}.{payload_b64}.{_b64url_encode(sig)}"
    return token, payload


def verify_hs256_jwt(token: str) -> dict[str, Any]:
    """Verify HS256 JWT signature, expiration, and revocation list."""
    parts = token.strip().split(".")
    if len(parts) != 3:
        raise ValueError("Invalid JWT structure")
    header_b64, payload_b64, sig_b64 = parts
    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        provided_sig = _b64url_decode(sig_b64)
    except Exception as exc:
        raise ValueError("Malformed JWT encoding") from exc

    if header.get("alg") != "HS256":
        raise ValueError("Unsupported JWT algorithm")

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(_get_jwt_secret().encode("utf-8"), signing_input, hashlib.sha256).digest()
    if not hmac.compare_digest(provided_sig, expected_sig):
        raise ValueError("Invalid JWT signature")

    now = int(time.time())
    exp = int(payload.get("exp", 0))
    if exp <= now:
        raise ValueError("JWT has expired")

    jti = str(payload.get("jti", ""))
    with _REVOKED_LOCK:
        _prune_revoked_locked(now)
        if jti and jti in _REVOKED_JTIS:
            raise ValueError("JWT has been revoked")

    return payload


class TokenIssueRequest(BaseModel):
    user_id: str = Field(default="researcher-01", min_length=1, max_length=128)
    role: str = Field(default="researcher", min_length=1, max_length=64)
    ttl_seconds: int = Field(default=3600, ge=60, le=86400)


class TokenRevokeRequest(BaseModel):
    token: str | None = Field(default=None, description="Optional raw JWT to revoke if not passed via Authorization header.")


@app.get("/auth/health")
def auth_health() -> dict[str, Any]:
    """Health check endpoint for gateway auth middleware."""
    return {
        "status": "ok",
        "service": "gateway-auth-middleware",
        "dev_mode": _is_dev_mode(),
        "port": 8070,
    }


@app.post("/auth/token")
def create_token(req: TokenIssueRequest) -> dict[str, Any]:
    """Issue a signed HS256 JWT token for internal chain access."""
    token, payload = issue_hs256_jwt(
        user_id=req.user_id.strip(),
        role=req.role.strip(),
        ttl_seconds=req.ttl_seconds,
    )
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": payload["exp"] - payload["iat"],
        "user_id": payload["sub"],
        "role": payload["role"],
        "jti": payload["jti"],
    }


@app.get("/auth/verify")
def verify_forward_auth(
    request: Request,
    response: Response,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Traefik ForwardAuth endpoint returning X-Chain-User-Id and X-Chain-Role."""
    raw_auth = (authorization or request.headers.get("authorization") or "").strip()
    if raw_auth.lower().startswith("bearer "):
        token = raw_auth[7:].strip()
        try:
            claims = verify_hs256_jwt(token)
        except ValueError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        user_id = str(claims.get("sub", "unknown"))
        role = str(claims.get("role", "researcher"))
        response.headers["X-Chain-User-Id"] = user_id
        response.headers["X-Chain-Role"] = role
        return {
            "authenticated": True,
            "mode": "jwt",
            "user_id": user_id,
            "role": role,
        }

    if _is_dev_mode():
        guest_id = request.headers.get("X-Chain-User-Id") or "dev-guest"
        guest_role = request.headers.get("X-Chain-Role") or "researcher"
        response.headers["X-Chain-User-Id"] = guest_id
        response.headers["X-Chain-Role"] = guest_role
        return {
            "authenticated": True,
            "mode": "dev-guest",
            "user_id": guest_id,
            "role": guest_role,
        }

    raise HTTPException(status_code=401, detail="Missing Bearer JWT token")


@app.post("/auth/revoke")
def revoke_token(
    req: TokenRevokeRequest | None = None,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Revoke a Bearer JWT token until its natural expiration."""
    token: str | None = req.token if req and req.token else None
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if not token:
        raise HTTPException(status_code=400, detail="Provide Bearer token in header or body.token")

    try:
        claims = verify_hs256_jwt(token)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc

    jti = str(claims.get("jti", ""))
    exp = int(claims.get("exp", int(time.time()) + 3600))
    if jti:
        with _REVOKED_LOCK:
            _REVOKED_JTIS[jti] = exp

    return {
        "revoked": True,
        "jti": jti,
        "user_id": claims.get("sub"),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8070)
