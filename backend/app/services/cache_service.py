import asyncio
import json
import logging
import time
from typing import Any

from app.core.config import settings

logger = logging.getLogger(__name__)

try:
    import redis.asyncio as redis_async
except ImportError:  # pragma: no cover - optional runtime package
    redis_async = None  # type: ignore[assignment]


class _MemoryTTLCache:
    """Bounded async-safe TTL cache used when Redis is unreachable or uninstalled."""

    def __init__(self, max_entries: int = 512) -> None:
        self._store: dict[str, tuple[float, str]] = {}
        self._max_entries = max_entries

    def _purge_expired(self) -> None:
        now = time.monotonic()
        expired = [k for k, (exp, _) in self._store.items() if exp <= now]
        for k in expired:
            self._store.pop(k, None)

    def get(self, key: str) -> str | None:
        item = self._store.get(key)
        if item is None:
            return None
        expires_at, payload = item
        if expires_at <= time.monotonic():
            self._store.pop(key, None)
            return None
        return payload

    def set(self, key: str, value: str, ttl_seconds: int) -> None:
        self._purge_expired()
        if len(self._store) >= self._max_entries and key not in self._store:
            # Evict earliest-expiring entry
            oldest_key = min(self._store.items(), key=lambda kv: kv[1][0])[0]
            self._store.pop(oldest_key, None)
        self._store[key] = (time.monotonic() + max(1, ttl_seconds), value)

    def delete(self, key: str) -> int:
        return 1 if self._store.pop(key, None) is not None else 0

    def delete_matching(self, substring: str) -> int:
        keys = [k for k in self._store.keys() if substring in k]
        for k in keys:
            self._store.pop(k, None)
        return len(keys)

    def clear(self) -> None:
        self._store.clear()


class CacheService:
    """Redis-backed async JSON cache with transparent TTL in-memory fallback."""

    def __init__(self) -> None:
        self._redis: Any = None
        self._memory = _MemoryTTLCache()
        self._backend = "disabled"
        self._hits = 0
        self._misses = 0

    @property
    def backend(self) -> str:
        if not settings.CACHE_ENABLED:
            return "disabled"
        return self._backend if self._redis is not None else "memory_fallback"

    async def init(self) -> None:
        if not settings.CACHE_ENABLED:
            self._backend = "disabled"
            return

        if redis_async is None or not settings.REDIS_URL:
            self._redis = None
            self._backend = "memory_fallback"
            logger.info("Redis client unavailable; using bounded TTL memory cache fallback")
            return

        try:
            client = redis_async.from_url(
                settings.REDIS_URL,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )
            await asyncio.wait_for(client.ping(), timeout=2.0)
            self._redis = client
            self._backend = "redis"
            logger.info("Connected to Redis cache")
        except Exception:
            self._redis = None
            self._backend = "memory_fallback"
            logger.info("Redis server unreachable; using bounded TTL memory cache fallback")

    async def close(self) -> None:
        if self._redis is not None:
            try:
                await self._redis.aclose()
            except Exception:
                pass
            self._redis = None
        self._memory.clear()

    async def get_json(self, key: str) -> Any | None:
        if not settings.CACHE_ENABLED:
            return None

        raw: str | None = None
        if self._redis is not None:
            try:
                raw = await self._redis.get(key)
            except Exception:
                logger.warning("Redis GET failed; falling back to memory cache")
                raw = self._memory.get(key)
        else:
            raw = self._memory.get(key)

        if raw is None:
            self._misses += 1
            return None

        try:
            parsed = json.loads(raw)
            self._hits += 1
            return parsed
        except Exception:
            self._misses += 1
            return None

    async def set_json(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        if not settings.CACHE_ENABLED:
            return

        ttl = ttl_seconds if ttl_seconds is not None else settings.CACHE_TTL_SECONDS
        serialized = json.dumps(value, default=str)

        if self._redis is not None:
            try:
                await self._redis.setex(key, max(1, ttl), serialized)
                return
            except Exception:
                logger.warning("Redis SETEX failed; storing in memory fallback")

        self._memory.set(key, serialized, ttl)

    async def delete(self, key: str) -> None:
        if not settings.CACHE_ENABLED:
            return

        if self._redis is not None:
            try:
                await self._redis.delete(key)
            except Exception:
                pass
        self._memory.delete(key)

    async def invalidate_conversation(self, conversation_id: int) -> None:
        """Invalidate all cached detail/usage entries referencing a conversation ID."""
        if not settings.CACHE_ENABLED:
            return

        marker = f"conv_{conversation_id}_"
        if self._redis is not None:
            try:
                pattern = f"{settings.CACHE_PREFIX}:*{marker}*"
                async for key in self._redis.scan_iter(match=pattern):
                    await self._redis.delete(key)
            except Exception:
                logger.warning("Redis invalidation failed for conversation %s", conversation_id)
        self._memory.delete_matching(marker)

    def stats(self) -> dict[str, Any]:
        return {
            "enabled": settings.CACHE_ENABLED,
            "backend": self.backend,
            "ttl_seconds": settings.CACHE_TTL_SECONDS,
            "hits": self._hits,
            "misses": self._misses,
        }


cache_service = CacheService()
