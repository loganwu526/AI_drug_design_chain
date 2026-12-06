"""Thread-safe sliding-window rate limiter with trusted-proxy, BYOK verification, and LRU eviction."""

from __future__ import annotations

from collections import OrderedDict, deque
from functools import lru_cache
import hashlib
import ipaddress
import os
import re
import threading
import time
from typing import Optional

from fastapi import HTTPException, Request

_BYOK_KEY_PATTERN = re.compile(r"^AIza[0-9A-Za-z_-]{20,128}$")
_DEFAULT_TRUSTED_CIDRS = (
    "127.0.0.0/8",
    "::1/128",
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
    "100.64.0.0/10",
)
_MAX_BUCKETS = 10_000
_CLEANUP_INTERVAL_OPS = 256

_BYOK_VERIFY_LOCK = threading.Lock()
_BYOK_VERIFY_CACHE: OrderedDict[str, tuple[bool, float]] = OrderedDict()
_BYOK_VERIFY_MAX_ENTRIES = 1024


@lru_cache(maxsize=16)
def _parse_trusted_proxy_networks(
    extra_csv: str,
) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    nets: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    entries = list(_DEFAULT_TRUSTED_CIDRS)
    if extra_csv:
        entries.extend(item.strip() for item in extra_csv.split(",") if item.strip())
    for item in entries:
        try:
            nets.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            continue
    return tuple(nets)


def _load_trusted_proxy_networks() -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    return _parse_trusted_proxy_networks(os.getenv("TRUSTED_PROXY_IPS", "").strip())


def _is_trusted_proxy(
    ip_str: str,
    networks: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...],
) -> bool:
    if not ip_str:
        return False
    try:
        addr = ipaddress.ip_address(ip_str.strip())
    except ValueError:
        return False
    return any(addr in net for net in networks)


def _hash_byok_key(byok_api_key: str) -> str:
    return hashlib.sha256(byok_api_key.strip().encode("utf-8")).hexdigest()[:24]


def mark_byok_verified(
    byok_api_key: Optional[str],
    valid: bool,
    *,
    ttl_seconds: float = 300.0,
) -> None:
    """Cache upstream BYOK key verification outcome (by SHA-256 hash) for a short TTL."""
    if not byok_api_key or not byok_api_key.strip():
        return
    key_hash = _hash_byok_key(byok_api_key)
    expires_at = time.monotonic() + max(10.0, float(ttl_seconds))
    with _BYOK_VERIFY_LOCK:
        _BYOK_VERIFY_CACHE[key_hash] = (bool(valid), expires_at)
        _BYOK_VERIFY_CACHE.move_to_end(key_hash)
        while len(_BYOK_VERIFY_CACHE) > _BYOK_VERIFY_MAX_ENTRIES:
            _BYOK_VERIFY_CACHE.popitem(last=False)


def get_byok_verification_status(byok_api_key: Optional[str]) -> Optional[bool]:
    """Return cached upstream verification result (True/False), or None if unknown/expired."""
    if not byok_api_key or not byok_api_key.strip():
        return None
    key_hash = _hash_byok_key(byok_api_key)
    now = time.monotonic()
    with _BYOK_VERIFY_LOCK:
        entry = _BYOK_VERIFY_CACHE.get(key_hash)
        if entry is None:
            return None
        valid, expires_at = entry
        if now > expires_at:
            _BYOK_VERIFY_CACHE.pop(key_hash, None)
            return None
        return valid


def is_valid_byok_key(byok_api_key: Optional[str]) -> bool:
    """Validate BYOK API key format and reject keys known to have failed verification."""
    if not byok_api_key:
        return False
    cleaned = byok_api_key.strip()
    if not _BYOK_KEY_PATTERN.match(cleaned):
        return False
    cached_status = get_byok_verification_status(cleaned)
    if cached_status is False:
        return False
    return True


def _extract_client_ip(request: Request) -> str:
    direct_ip = request.client.host if (request.client and request.client.host) else "unknown"
    forwarded_for = request.headers.get("x-forwarded-for", "").strip()
    if not forwarded_for:
        return direct_ip

    trusted_nets = _load_trusted_proxy_networks()
    if not _is_trusted_proxy(direct_ip, trusted_nets):
        return direct_ip

    chain = [part.strip() for part in forwarded_for.split(",") if part.strip()]
    for candidate in reversed(chain):
        if not _is_trusted_proxy(candidate, trusted_nets):
            return candidate
    return chain[0] if chain else direct_ip


class RateLimiter:
    """Bounded in-memory per-minute sliding-window rate limiter with LRU eviction."""

    def __init__(self, max_buckets: int = _MAX_BUCKETS) -> None:
        self._lock = threading.Lock()
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._max_buckets = max(100, max_buckets)
        self._ops_since_cleanup = 0

    def _evict_stale_locked(self, cutoff: float) -> None:
        stale_keys: list[str] = []
        for key, q in self._hits.items():
            while q and q[0] < cutoff:
                q.popleft()
            if not q:
                stale_keys.append(key)
        for key in stale_keys:
            self._hits.pop(key, None)

        while len(self._hits) > self._max_buckets:
            self._hits.popitem(last=False)

    def _consume_bucket(self, bucket_key: str, limit: int, detail_msg: str) -> int:
        now = time.monotonic()
        cutoff = now - 60.0

        with self._lock:
            self._ops_since_cleanup += 1
            if self._ops_since_cleanup >= _CLEANUP_INTERVAL_OPS or len(self._hits) > self._max_buckets:
                self._evict_stale_locked(cutoff)
                self._ops_since_cleanup = 0

            q = self._hits.get(bucket_key)
            if q is None:
                q = deque()
                self._hits[bucket_key] = q
            else:
                self._hits.move_to_end(bucket_key)

            while q and q[0] < cutoff:
                q.popleft()

            if len(q) >= limit:
                retry_after = max(1, int(60.0 - (now - q[0])) + 1)
                raise HTTPException(
                    status_code=429,
                    detail=detail_msg.format(limit=limit, retry_after=retry_after),
                    headers={"Retry-After": str(retry_after)},
                )
            q.append(now)

            if len(self._hits) > self._max_buckets:
                self._hits.popitem(last=False)
            return len(q)

    def check_and_consume_scoped(
        self,
        scope: str,
        key: str,
        limit_per_min: int,
        *,
        detail: Optional[str] = None,
    ) -> int:
        """Enforce a custom per-minute sliding-window quota for a named scope."""
        if os.getenv("ALPHAGENOME_DISABLE_RATE_LIMIT", "").strip().lower() in {"1", "true", "yes"}:
            return 0
        safe_limit = max(1, int(limit_per_min))
        msg = detail or (
            "請求過於頻繁，已達每分鐘上限 ({limit} 次/分鐘)，請於 {retry_after} 秒後重試。"
        )
        return self._consume_bucket(f"scope:{scope}:{key}", safe_limit, msg)

    def check_and_consume(
        self,
        request: Request,
        *,
        user: Optional[dict] = None,
        byok_api_key: Optional[str] = None,
        allow_byok_boost: bool = True,
    ) -> tuple[str, str, int]:
        """Validate rate limit and return (actor_type, actor_id, limit_per_min)."""
        valid_byok = allow_byok_boost and is_valid_byok_key(byok_api_key)
        client_ip = _extract_client_ip(request)

        if os.getenv("ALPHAGENOME_DISABLE_RATE_LIMIT", "").strip().lower() in {"1", "true", "yes"}:
            actor_type = "byok" if valid_byok else ("user" if user else "guest")
            actor_id = str(user["user_id"]) if user else f"ip:{client_ip}"
            return actor_type, actor_id, 9999

        if valid_byok:
            actor_type = "byok"
            actor_id = str(user["user_id"]) if user else f"byok:{client_ip}"
            limit = 120
        elif user is not None:
            actor_type = "user"
            actor_id = str(user["user_id"])
            limit = 60
        else:
            actor_type = "guest"
            actor_id = f"ip:{client_ip}"
            try:
                limit = max(1, int(os.getenv("GUEST_RATE_LIMIT_PER_MIN", "15")))
            except ValueError:
                limit = 15

        self._consume_bucket(
            f"{actor_type}:{actor_id}",
            limit,
            (
                "已達目前每分鐘請求上限 ({limit} 次/分鐘)。"
                "請於 {retry_after} 秒後重試，或登入研究員帳號 / 輸入有效自帶金鑰 (BYOK) 解鎖更高配額。"
            ),
        )
        return actor_type, actor_id, limit


_LIMITER = RateLimiter()


def get_rate_limiter() -> RateLimiter:
    """Return global RateLimiter singleton."""
    return _LIMITER
