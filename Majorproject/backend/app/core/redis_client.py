"""Redis async client with NullClient fallback."""
import json
from typing import AsyncGenerator


class _NullRedisClient:
    def is_available(self): return False
    async def connect(self): pass
    async def close(self): pass
    async def publish(self, channel: str, message: str): pass
    async def subscribe(self, channel: str) -> AsyncGenerator:
        return
        yield  # make it an async generator
    async def set_cache(self, key: str, value: str, ttl: int = 3600): pass
    async def get_cache(self, key: str): return None
    async def push_task(self, queue: str, task_data: dict): pass
    async def pop_task(self, queue: str): return None


try:
    import redis.asyncio as aioredis  # noqa: F401

    class RedisClient:
        def __init__(self):
            self._client = None

        def is_available(self):
            return self._client is not None

        async def connect(self):
            from app.core.config import settings
            self._client = aioredis.Redis(
                host=settings.redis_host,
                port=settings.redis_port,
                password=settings.redis_password or None,
                decode_responses=True,
            )
            await self._client.ping()

        async def close(self):
            if self._client:
                await self._client.aclose()

        async def publish(self, channel: str, message: str):
            if self._client:
                await self._client.publish(channel, message)

        async def subscribe(self, channel: str) -> AsyncGenerator:
            if not self._client:
                return
            pubsub = self._client.pubsub()
            await pubsub.subscribe(channel)
            async for msg in pubsub.listen():
                if msg["type"] == "message":
                    yield msg["data"]

        async def set_cache(self, key: str, value: str, ttl: int = 3600):
            if self._client:
                await self._client.setex(key, ttl, value)

        async def get_cache(self, key: str):
            if self._client:
                return await self._client.get(key)
            return None

        async def push_task(self, queue: str, task_data: dict):
            if self._client:
                await self._client.rpush(queue, json.dumps(task_data))

        async def pop_task(self, queue: str):
            if self._client:
                data = await self._client.lpop(queue)
                return json.loads(data) if data else None
            return None

    redis_client = RedisClient()

except ImportError:
    RedisClient = _NullRedisClient  # type: ignore — class alias
    redis_client = _NullRedisClient()  # type: ignore
