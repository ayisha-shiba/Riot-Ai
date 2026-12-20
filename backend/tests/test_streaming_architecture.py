import asyncio
from contextlib import asynccontextmanager
import json
from unittest.mock import patch

import httpx
import pytest
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import settings
from app.core.database import get_db
from app.main import app
from app.models.conversation import Conversation
from app.services import conversation_service
from app.services.token_service import build_context_plan


@asynccontextmanager
async def _test_session():
    engine = create_async_engine(settings.DATABASE_URL, poolclass=NullPool)
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    created_ids: list[int] = []
    try:
        async with session_factory() as session:
            yield session, created_ids
            if created_ids:
                await session.execute(
                    delete(Conversation).where(Conversation.id.in_(created_ids))
                )
                await session.commit()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_stream_headers_and_progressive_chunks():
    async with _test_session() as (db, created_ids):
        async def fake_stream(message, history=None, summary=None, **_kwargs):
            plan = build_context_plan(history=history or [], current_message=message, summary=summary)
            yield {"type": "chunk", "text": "Chunk 1. "}
            await asyncio.sleep(0.01)
            yield {"type": "chunk", "text": "Chunk 2."}
            yield {
                "type": "usage",
                "usage": {
                    "input_tokens": 12,
                    "output_tokens": 6,
                    "total_tokens": 18,
                    "cache_read_tokens": 0,
                    "model_name": settings.GEMINI_MODEL,
                    "finish_reason": "STOP",
                },
                "context_plan": plan,
            }

        async def override_get_db():
            yield db

        app.dependency_overrides[get_db] = override_get_db
        try:
            with patch("app.main.stream_langchain_response_with_usage", side_effect=fake_stream):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    resp = await client.post(
                        "/api/v1/chat/stream",
                        json={"message": "Stream test"},
                    )
                    assert resp.status_code == 200
                    assert "no-cache" in resp.headers.get("cache-control", "")
                    assert resp.headers.get("x-accel-buffering") == "no"
                    assert resp.headers.get("x-content-type-options") == "nosniff"
                    assert '"text": "Chunk 1. "' in resp.text
                    assert '"text": "Chunk 2."' in resp.text
                    assert "event: conversation" in resp.text
                    assert "data: [DONE]" in resp.text

                    conv_line = next(
                        line for line in resp.text.splitlines()
                        if line.startswith("data: ") and '"conversation_id"' in line
                    )
                    conv_id = json.loads(conv_line[6:])["conversation_id"]
                    created_ids.append(conv_id)

                    msgs = await conversation_service.get_conversation_messages(db, conv_id)
                    assert len(msgs) == 2
                    assert msgs[1].content == "Chunk 1. Chunk 2."
        finally:
            app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_mid_stream_error_does_not_mark_complete_or_persist_partial():
    async with _test_session() as (db, created_ids):
        conv = await conversation_service.create_conversation(db, title="Partial Error Test")
        conv_id = conv.id
        created_ids.append(conv_id)

        async def failing_stream(message, history=None, summary=None, **_kwargs):
            yield {"type": "chunk", "text": "Partial reply..."}
            raise RuntimeError("Upstream stream failed")

        async def override_get_db():
            yield db

        app.dependency_overrides[get_db] = override_get_db
        try:
            with patch("app.main.stream_langchain_response_with_usage", side_effect=failing_stream):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    resp = await client.post(
                        "/api/v1/chat/stream",
                        json={"message": "Trigger failure", "conversation_id": conv_id},
                    )
                    assert resp.status_code == 200
                    assert '"text": "Partial reply..."' in resp.text
                    assert "event: error" in resp.text
                    assert "data: [DONE]" not in resp.text
                    assert "event: conversation" not in resp.text

            # Only the user message should exist; partial assistant text must NOT be saved
            msgs = await conversation_service.get_conversation_messages(db, conv_id)
            assert len(msgs) == 1
            assert msgs[0].role == "user"
        finally:
            app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_client_disconnect_closes_stream_and_skips_partial_save():
    async with _test_session() as (db, created_ids):
        conv = await conversation_service.create_conversation(db, title="Disconnect Test")
        conv_id = conv.id
        created_ids.append(conv_id)

        stream_closed = False

        async def long_stream(message, history=None, summary=None, **_kwargs):
            nonlocal stream_closed
            try:
                yield {"type": "chunk", "text": "First chunk"}
                yield {"type": "chunk", "text": "Second chunk"}
                yield {"type": "chunk", "text": "Third chunk"}
            finally:
                stream_closed = True

        async def override_get_db():
            yield db

        app.dependency_overrides[get_db] = override_get_db
        try:
            with (
                patch("app.main.stream_langchain_response_with_usage", side_effect=long_stream),
                patch("starlette.requests.Request.is_disconnected", side_effect=[False, True]),
            ):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    resp = await client.post(
                        "/api/v1/chat/stream",
                        json={"message": "Stop mid-stream", "conversation_id": conv_id},
                    )
                    assert resp.status_code == 200
                    assert '"text": "First chunk"' in resp.text
                    assert "Second chunk" not in resp.text
                    assert "data: [DONE]" not in resp.text

            assert stream_closed is True
            msgs = await conversation_service.get_conversation_messages(db, conv_id)
            assert len(msgs) == 1
            assert msgs[0].role == "user"
        finally:
            app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_concurrent_streaming_requests():
    async def shared_fake_stream(message, history=None, summary=None, **_kwargs):
        plan = build_context_plan(history=history or [], current_message=message, summary=summary)
        yield {"type": "chunk", "text": f"Echo: {message}"}
        await asyncio.sleep(0.02)
        yield {"type": "chunk", "text": " [done]"}
        yield {
            "type": "usage",
            "usage": {
                "input_tokens": 10,
                "output_tokens": 4,
                "total_tokens": 14,
                "cache_read_tokens": 0,
                "model_name": settings.GEMINI_MODEL,
                "finish_reason": "STOP",
            },
            "context_plan": plan,
        }

    engine = create_async_engine(settings.DATABASE_URL, poolclass=NullPool)
    sf = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    created_ids: list[int] = []

    async def override_get_db():
        async with sf() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    try:
        async with sf() as setup_db:
            c1 = await conversation_service.create_conversation(setup_db, title="Concurrent A")
            c2 = await conversation_service.create_conversation(setup_db, title="Concurrent B")
            created_ids.extend([c1.id, c2.id])

        with patch("app.main.stream_langchain_response_with_usage", side_effect=shared_fake_stream):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r1, r2 = await asyncio.gather(
                    client.post("/api/v1/chat/stream", json={"message": "Alpha", "conversation_id": created_ids[0]}),
                    client.post("/api/v1/chat/stream", json={"message": "Beta", "conversation_id": created_ids[1]}),
                )

        assert r1.status_code == 200 and "Echo: Alpha" in r1.text and "data: [DONE]" in r1.text
        assert r2.status_code == 200 and "Echo: Beta" in r2.text and "data: [DONE]" in r2.text
    finally:
        app.dependency_overrides.clear()
        if created_ids:
            async with sf() as cleanup_db:
                await cleanup_db.execute(delete(Conversation).where(Conversation.id.in_(created_ids)))
                await cleanup_db.commit()
        await engine.dispose()
