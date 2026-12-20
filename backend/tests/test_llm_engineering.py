from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from langchain_core.messages import AIMessage
from pydantic import ValidationError
import pytest
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import settings
from app.core.database import get_db
from app.main import app
from app.models.conversation import Conversation
from app.schemas.chat import GenerationConfig, RIOTStructuredResponse
from app.services import conversation_service, langchain_service, prompt_service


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


def test_prompt_templates_and_instruction_separation():
    templates = prompt_service.list_prompt_templates()
    ids = {t["id"] for t in templates}
    assert {"general", "coder", "tutor", "concise", "analyst"}.issubset(ids)

    # Unknown template falls back to general
    assert prompt_service.get_prompt_template("nonexistent").id == "general"

    prompt = langchain_service.build_prompt_template("coder")
    few_shot = langchain_service.build_few_shot_messages("coder")
    memory = langchain_service.build_memory_messages("User prefers Python 3.12.")
    history = langchain_service.format_chat_history([
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ])

    msgs = prompt.format_messages(
        few_shot=few_shot,
        memory=memory,
        history=history,
        message="Write a helper.",
    )
    assert msgs[0].type == "system"
    assert "Instruction Hierarchy" in msgs[0].content
    assert msgs[1].type == "system"
    assert "Developer instructions (Software Engineer)" in msgs[1].content
    assert len(few_shot) >= 2
    assert msgs[-1].type == "human"
    assert msgs[-1].content == "Write a helper."


def test_model_capabilities_and_parameter_filtering():
    caps = langchain_service.get_model_capabilities("gemini-3.5-flash-lite")
    assert caps["supported_parameters"]["seed"] is True
    assert caps["supported_parameters"]["temperature"] is False
    assert caps["supported_parameters"]["frequency_penalty"] is False
    assert caps["supported_parameters"]["presence_penalty"] is False
    assert "temperature" in caps["ignored_parameters"]
    assert "frequency_penalty" in caps["unsupported_parameters"]

    cfg = GenerationConfig(
        temperature=0.5,
        top_p=0.9,
        top_k=30,
        seed=42,
        frequency_penalty=0.3,
        presence_penalty=0.3,
        max_output_tokens=512,
    )
    llm_kwargs, skipped, applied = langchain_service.resolve_generation_parameters(
        model_name="gemini-3.5-flash-lite",
        config=cfg,
    )
    assert llm_kwargs == {"max_output_tokens": 512, "seed": 42}
    assert applied == {"max_output_tokens": 512, "seed": 42}
    assert set(skipped) == {
        "temperature",
        "top_p",
        "top_k",
        "frequency_penalty",
        "presence_penalty",
    }


def test_structured_response_pydantic_validation():
    valid = RIOTStructuredResponse(
        answer="Use async endpoints.",
        summary="FastAPI supports async.",
        suggestions=["Show an example"],
        confidence="high",
        limitations=["Assumes ASGI server"],
    )
    assert valid.confidence == "high"
    assert valid.limitations == ["Assumes ASGI server"]

    with pytest.raises(ValidationError):
        RIOTStructuredResponse(
            answer="ok",
            summary="ok",
            suggestions=[],
            confidence="certain",  # invalid Literal
        )

    with pytest.raises(ValidationError):
        RIOTStructuredResponse(
            answer="ok",
            summary="ok",
            suggestions=[],
            extra_field="nope",  # extra='forbid'
        )


@pytest.mark.asyncio
async def test_structured_retry_recovers_from_invalid_json():
    bad_raw = AIMessage(content="{not valid json")
    good_parsed = RIOTStructuredResponse(
        answer="Recovered answer.",
        summary="Recovered summary.",
        suggestions=["Next step"],
        confidence="medium",
        limitations=["Retry was required"],
    )
    good_raw = AIMessage(
        content=good_parsed.model_dump_json(),
        usage_metadata={"input_tokens": 30, "output_tokens": 25, "total_tokens": 55},
        response_metadata={"finish_reason": "STOP", "model_name": settings.GEMINI_MODEL},
    )

    fake_structured_llm = MagicMock()
    fake_structured_llm.ainvoke = AsyncMock(side_effect=[
        {"parsed": None, "raw": bad_raw, "parsing_error": ValueError("Bad JSON")},
        {"parsed": good_parsed, "raw": good_raw, "parsing_error": None},
    ])

    fake_llm = MagicMock()
    fake_llm.with_structured_output.return_value = fake_structured_llm

    with patch("app.services.langchain_service._get_llm_for_config", return_value=(fake_llm, [], {"max_output_tokens": 1024})):
        result = await langchain_service.generate_structured_langchain_response(
            message="Explain retry",
            prompt_template="coder",
        )

    assert result["data"].answer == "Recovered answer."
    assert result["validation_attempts"] == 2
    assert result["token_metadata"]["is_exact"] is True
    assert fake_structured_llm.ainvoke.await_count == 2


@pytest.mark.asyncio
async def test_structured_raises_after_exhausting_retries():
    bad_raw = AIMessage(content="{still bad json")
    fake_structured_llm = MagicMock()
    fake_structured_llm.ainvoke = AsyncMock(return_value={
        "parsed": None,
        "raw": bad_raw,
        "parsing_error": ValueError("Still invalid"),
    })
    fake_llm = MagicMock()
    fake_llm.with_structured_output.return_value = fake_structured_llm

    with patch("app.services.langchain_service._get_llm_for_config", return_value=(fake_llm, [], {"max_output_tokens": 1024})):
        with pytest.raises(ValueError, match="Failed to produce a valid structured response"):
            await langchain_service.generate_structured_langchain_response("Fail please")


@pytest.mark.asyncio
async def test_live_config_and_structured_endpoints():
    async with _test_session() as (db, created_ids):
        async def override_get_db():
            yield db

        app.dependency_overrides[get_db] = override_get_db
        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test", timeout=30.0) as client:
                # 1. Config endpoint
                cfg_resp = await client.get("/api/v1/config/llm")
                assert cfg_resp.status_code == 200
                cfg = cfg_resp.json()
                assert cfg["provider"] == "gemini"
                assert cfg["supported_parameters"]["json_schema"] is True
                assert len(cfg["prompt_templates"]) >= 5

                # 2. Backward-compatible structured endpoint
                s_resp = await client.post(
                    "/api/v1/chat/structured",
                    json={"message": "What is REST API in 2 sentences?", "prompt_template": "concise"},
                )
                assert s_resp.status_code == 200
                s_data = RIOTStructuredResponse.model_validate(s_resp.json())
                assert len(s_data.answer) > 0
                assert len(s_data.summary) > 0

                # 3. Detailed structured endpoint with DB persistence + metadata
                d_resp = await client.post(
                    "/api/v1/chat/structured/detailed",
                    json={
                        "message": "Give one quick tip for writing clean Python.",
                        "prompt_template": "coder",
                        "generation_config": {"seed": 42, "frequency_penalty": 0.5},
                    },
                )
                assert d_resp.status_code == 200
                detailed = d_resp.json()
                conv_id = detailed["conversation_id"]
                created_ids.append(conv_id)

                assert detailed["metadata"]["structured_output"] is True
                assert detailed["metadata"]["prompt_template"] == "coder"
                assert "frequency_penalty" in detailed["metadata"]["parameters_ignored"]
                assert detailed["metadata"]["is_exact"] is True
                assert detailed["conversation_usage"]["total_tokens"] > 0

                # Reload from DB and ensure structured_data persisted
                msgs = await conversation_service.get_conversation_messages(db, conv_id)
                assert len(msgs) == 2
                assert msgs[1].metadata_["structured_data"]["answer"] == detailed["data"]["answer"]
        finally:
            app.dependency_overrides.clear()
