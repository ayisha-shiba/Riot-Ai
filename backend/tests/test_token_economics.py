from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, patch

import httpx
from langchain_core.messages import AIMessageChunk
import pytest
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import settings
from app.core.database import get_db
from app.main import app
from app.models.conversation import Conversation
from app.services import conversation_service, token_service
from app.services.langchain_service import stream_langchain_response_with_usage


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


def test_tiktoken_estimation_and_compression():
    assert token_service.estimate_tokens("") == 0
    assert token_service.estimate_tokens(None) == 0
    assert token_service.estimate_tokens("Hello RIOT") > 0
    assert token_service.estimate_message_tokens("user", "Hello") > token_service.estimate_tokens("Hello")

    raw = "Line 1   has    spaces\n\n\n\nLine 2\n```python\nx =   1\n\n\ny = 2\n```\n"
    compressed = token_service.compress_text(raw)
    assert "Line 1 has spaces\n\nLine 2" in compressed
    # Code blocks remain untouched
    assert "x =   1\n\n\ny = 2" in compressed


def test_message_pair_preservation_and_budget_reservation():
    history = [
        {"role": "user", "content": "Old question " + ("alpha " * 80)},
        {"role": "assistant", "content": "Old answer " + ("beta " * 80)},
        {"role": "user", "content": "Recent question " + ("gamma " * 25)},
        {"role": "assistant", "content": "Recent answer " + ("delta " * 25)},
    ]

    # Budget enough for system prompt (188 tok) + summary (39) + current msg (8) + output (150) + 2nd pair (~67) ONLY
    plan = token_service.build_context_plan(
        history=history,
        current_message="Follow-up?",
        summary="User likes concise technical answers.",
        max_input_tokens=530,
        max_output_tokens=150,
    )

    assert len(plan.selected_history) == 2
    assert plan.selected_history[0]["role"] == "user"
    assert plan.selected_history[1]["role"] == "assistant"
    assert "Recent question" in plan.selected_history[0]["content"]
    assert plan.dropped_messages_count == 2
    assert plan.summary_tokens > 0
    assert plan.system_tokens > 0
    assert plan.user_message_tokens > 0


def test_partial_pair_is_never_orphaned_when_assistant_overflows():
    # If newest pair is [user_small, assistant_huge], and only user_small would fit by size,
    # pair preservation drops the whole pair instead of leaving an unanswered/orphaned turn,
    # or if older pair + tiny user... specifically test [user(big), assistant(small)]!
    history = [
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "First answer"},
        {"role": "user", "content": "Very large user question " + ("word " * 300)},
        {"role": "assistant", "content": "Short answer"},
    ]

    plan = token_service.build_context_plan(
        history=history,
        current_message="Next?",
        max_input_tokens=500,
        max_output_tokens=150,
    )

    # Without pair preservation, "Short answer" alone would have fit while its user question overflowed!
    # With pair preservation + newest-to-oldest break, no orphan assistant answer is kept.
    assert len(plan.selected_history) == 0
    assert plan.dropped_messages_count == 4


def test_oversized_user_message_handling_and_summary_compression(monkeypatch):
    monkeypatch.setattr(settings, "MAX_USER_MESSAGE_TOKENS", 120)
    monkeypatch.setattr(settings, "MAX_SUMMARY_TOKENS", 60)

    oversized_prompt = "Important intro. " + ("redundant detail " * 250) + " Final question."
    oversized_summary = "Key user goal: build RIOT. " + ("extra note " * 120)

    plan = token_service.build_context_plan(
        history=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
        current_message=oversized_prompt,
        summary=oversized_summary,
        max_input_tokens=800,
        max_output_tokens=150,
    )

    assert plan.user_message_truncated is True
    assert "[... truncated to fit token budget ...]" in plan.prepared_message
    assert token_service.estimate_tokens(plan.prepared_message) <= 120
    assert plan.summary_compressed is True
    assert token_service.estimate_tokens(plan.prepared_summary) <= 60


def test_actual_vs_estimated_usage_and_cost_calculation():
    actual_meta = token_service.build_token_usage_metadata(
        model="gemini-3.5-flash-lite",
        estimated_input_tokens=100,
        estimated_output_tokens=50,
        actual_usage={"input_tokens": 120, "output_tokens": 40, "cache_read_tokens": 0},
    )
    assert actual_meta["is_exact"] is True
    assert actual_meta["usage_source"] == "gemini_actual"
    assert actual_meta["input_tokens"] == 120
    assert actual_meta["output_tokens"] == 40
    assert actual_meta["total_tokens"] == 160
    assert actual_meta["actual_input_tokens"] == 120
    assert actual_meta["estimated_input_tokens"] == 100
    # 120 * 0.10/1M + 40 * 0.40/1M = 0.000012 + 0.000016 = 0.000028
    assert actual_meta["estimated_cost_usd"] == pytest.approx(0.000028, abs=1e-9)

    est_meta = token_service.build_token_usage_metadata(
        model="gemini-3.5-flash",
        estimated_input_tokens=1000,
        estimated_output_tokens=500,
        actual_usage=None,
    )
    assert est_meta["is_exact"] is False
    assert est_meta["usage_source"] == "tiktoken_estimate"
    assert est_meta["actual_input_tokens"] is None
    assert est_meta["input_tokens"] == 1000
    assert est_meta["output_tokens"] == 500
    # 1000 * 0.30/1M + 500 * 2.50/1M = 0.0003 + 0.00125 = 0.00155
    assert est_meta["estimated_cost_usd"] == pytest.approx(0.00155, abs=1e-9)


@pytest.mark.asyncio
async def test_gemini_count_tokens_live_and_fallback():
    live_count = await token_service.count_tokens_with_gemini(
        "Hello RIOT, count these tokens.",
        model=settings.GEMINI_MODEL,
    )
    assert live_count["is_exact"] is True
    assert live_count["source"] == "gemini_count_tokens"
    assert live_count["tokens"] > 0

    with patch.object(
        token_service,
        "_get_gemini_count_client",
        side_effect=RuntimeError("Simulated count_tokens outage"),
    ):
        fallback = await token_service.count_tokens_with_gemini("Hello RIOT")
        assert fallback["is_exact"] is False
        assert fallback["source"] == "tiktoken_estimate"
        assert fallback["tokens"] == token_service.estimate_tokens("Hello RIOT")


@pytest.mark.asyncio
async def test_langchain_stream_accumulates_actual_usage_metadata():
    chunk1 = AIMessageChunk(
        content=[{"type": "text", "text": "Hello ", "index": 0}],
        usage_metadata={"input_tokens": 20, "output_tokens": 3, "total_tokens": 23},
        response_metadata={"model_provider": "google_genai"},
    )
    chunk2 = AIMessageChunk(
        content=[{"type": "text", "text": "world!", "index": 0}],
        usage_metadata={"input_tokens": 0, "output_tokens": 4, "total_tokens": 4},
        response_metadata={"finish_reason": "STOP", "model_name": settings.GEMINI_MODEL},
    )

    async def fake_astream(_inputs):
        yield chunk1
        yield chunk2

    fake_runnable = type("FakeRunnable", (), {"astream": staticmethod(fake_astream)})()
    fake_prompt = type("FakePrompt", (), {"__or__": lambda self, _other: fake_runnable})()

    with patch("app.services.langchain_service.build_prompt_template", return_value=fake_prompt):
        events = []
        async for ev in stream_langchain_response_with_usage("Hi"):
            events.append(ev)

    texts = [e["text"] for e in events if e["type"] == "chunk"]
    usage_events = [e for e in events if e["type"] == "usage"]
    assert "".join(texts) == "Hello world!"
    assert len(usage_events) == 1
    assert usage_events[0]["usage"]["input_tokens"] == 20
    assert usage_events[0]["usage"]["output_tokens"] == 7
    assert usage_events[0]["usage"]["finish_reason"] == "STOP"


@pytest.mark.asyncio
async def test_live_stream_persists_actual_usage_and_exposes_usage_endpoints():
    async with _test_session() as (db, created_ids):
        async def override_get_db():
            yield db

        app.dependency_overrides[get_db] = override_get_db
        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test", timeout=30.0) as client:
                stream_resp = await client.post(
                    "/api/v1/chat/stream",
                    json={"message": "Reply with exactly: Token test ok."},
                )
                assert stream_resp.status_code == 200
                assert "data: [DONE]" in stream_resp.text
                assert '"conversation_usage"' in stream_resp.text

                # Extract conversation_id from SSE payload
                conv_line = next(
                    line for line in stream_resp.text.splitlines()
                    if line.startswith("data: ") and '"conversation_id"' in line
                )
                import json
                conv_payload = json.loads(conv_line[6:])
                conv_id = conv_payload["conversation_id"]
                created_ids.append(conv_id)

                meta = conv_payload["metadata"]
                assert meta["is_exact"] is True
                assert meta["usage_source"] == "gemini_actual"
                assert meta["actual_input_tokens"] > 0
                assert meta["actual_output_tokens"] > 0
                assert meta["estimated_cost_usd"] > 0

                # Verify GET /usage endpoint
                usage_resp = await client.get(f"/api/v1/conversations/{conv_id}/usage")
                assert usage_resp.status_code == 200
                usage_data = usage_resp.json()
                assert usage_data["conversation_id"] == conv_id
                assert usage_data["exact_turns"] == 1
                assert usage_data["actual_input_tokens"] == meta["actual_input_tokens"]
                assert usage_data["total_cost_usd"] == pytest.approx(meta["estimated_cost_usd"], abs=1e-9)

                # Verify GET /conversations/{id} includes token_usage
                detail_resp = await client.get(f"/api/v1/conversations/{conv_id}")
                assert detail_resp.status_code == 200
                assert detail_resp.json()["token_usage"]["total_tokens"] == usage_data["total_tokens"]

                # Verify POST /api/v1/tokens/count
                count_resp = await client.post(
                    "/api/v1/tokens/count",
                    json={"text": "Hello RIOT", "use_gemini": True},
                )
                assert count_resp.status_code == 200
                assert count_resp.json()["is_exact"] is True
                assert count_resp.json()["tokens"] > 0
        finally:
            app.dependency_overrides.clear()
