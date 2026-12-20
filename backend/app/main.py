
import asyncio
from contextlib import asynccontextmanager
import json
import logging
import time

from fastapi import FastAPI, Request, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from google.genai import errors

from app.core.config import settings
from app.core.database import get_db
from app.core.security import (
    assess_prompt_injection,
    build_cache_key,
    extract_client_scope,
    install_log_redaction,
    verify_api_access,
)
from app.schemas.chat import (
    ChatRequest,
    ConversationDetailResponse,
    ConversationResponse,
    ConversationTokenUsageResponse,
    LLMConfigInfoResponse,
    RIOTStructuredResponse,
    StructuredChatDetailedResponse,
    TokenCountRequest,
    TokenCountResponse,
)
from app.services.cache_service import cache_service
from app.services.conversation_service import (
    create_conversation,
    get_all_conversations,
    get_conversation,
    get_conversation_messages,
    get_conversation_token_usage,
    get_unsummarized_messages,
    save_message,
    summarize_conversation_token_usage,
)
from app.services.langchain_service import (
    generate_structured_langchain_response,
    get_model_capabilities,
    stream_langchain_response_with_usage,
)
from app.services.summary_service import (
    enqueue_conversation_summarization,
    has_reached_summary_threshold,
    start_summary_worker,
    stop_summary_worker,
)
from app.services.token_service import (
    build_token_usage_metadata,
    count_tokens_with_gemini,
    estimate_tokens,
)
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

limiter = Limiter(key_func=get_remote_address)

logging.basicConfig(level=logging.INFO)
install_log_redaction()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await cache_service.init()
    start_summary_worker()
    try:
        yield
    finally:
        await stop_summary_worker()
        await cache_service.close()


app = FastAPI(
    title="RIOT AI Assistant",
    description="Full-stack AI application powered by Gemini",
    version="1.0.0",
    lifespan=lifespan,
)


async def _custom_rate_limit_handler(_request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={
            "detail": f"Rate limit exceeded ({exc.detail}). Please slow down and try again shortly."
        },
        headers={"Retry-After": "60"},
    )


app.state.limiter = limiter
app.add_exception_handler(
    RateLimitExceeded,
    _custom_rate_limit_handler,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


def _format_error_detail(exc: Exception) -> str:
    if isinstance(exc, errors.APIError):
        if exc.code in (429, 503, 504):
            return "RIOT AI is currently experiencing high demand. Please try again in a moment."
        if exc.code in (401, 403):
            return "RIOT AI authentication failed. Please check the backend API key."
        if exc.code == 400:
            return "RIOT AI rejected the request configuration."

    return "RIOT encountered an error generating the response."


@app.get("/")
async def home():
    return {"message": "Welcome to RIOT AI Assistant"}


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


@app.post("/api/v1/chat/stream", dependencies=[Depends(verify_api_access)])
@limiter.limit(settings.RATE_LIMIT_CHAT)
async def stream_chat(
    request: Request,
    chat_request: ChatRequest,
    db: AsyncSession = Depends(get_db),
):
    # 0. Request validation & prompt-injection defense
    if len(chat_request.message) > settings.MAX_REQUEST_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Message exceeds maximum allowed length ({settings.MAX_REQUEST_CHARS} characters).",
        )

    assessment = assess_prompt_injection(chat_request.message)
    if assessment.risk_level == "high" and settings.PROMPT_INJECTION_BLOCK_MODE:
        raise HTTPException(
            status_code=400,
            detail="Request blocked by prompt-injection safety filter.",
        )

    safe_user_message = assessment.sanitized_text

    # 1. Create or retrieve conversation
    if chat_request.conversation_id is None:
        conversation = await create_conversation(
            db,
            title=safe_user_message[:30],
        )
    else:
        conversation = await get_conversation(
            db,
            chat_request.conversation_id,
        )

        if conversation is None:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found",
            )

        # Enforce optional per-conversation API cost cap before calling Gemini
        if settings.MAX_CONVERSATION_COST_USD is not None:
            current_usage = await get_conversation_token_usage(db, conversation.id)
            if current_usage["total_cost_usd"] >= settings.MAX_CONVERSATION_COST_USD:
                raise HTTPException(
                    status_code=402,
                    detail="Conversation cost limit reached. Start a new chat or raise MAX_CONVERSATION_COST_USD.",
                )

    conversation_id = conversation.id
    conversation_summary = conversation.summary
    summary_last_message_id = conversation.summary_last_message_id

    # 2. Retrieve only unsummarized history before saving current message
    unsummarized_messages = await get_unsummarized_messages(
        db,
        conversation_id,
        summary_last_message_id,
    )

    history = [
        {
            "role": message.role,
            "content": message.content,
        }
        for message in unsummarized_messages
    ]

    # 3. Save current user message and invalidate cached views
    await save_message(
        db,
        conversation_id,
        "user",
        safe_user_message,
    )
    await cache_service.invalidate_conversation(conversation_id)

    # 4. Generate streamed response
    async def event_generator():
        sent_chunks = False
        chunk_count = 0
        full_response = []
        stream_usage = {}
        context_plan = None
        started_at = time.perf_counter()

        stream_iter = stream_langchain_response_with_usage(
            message=safe_user_message,
            history=history,
            summary=conversation_summary,
            prompt_template=chat_request.prompt_template,
            generation_config=chat_request.generation_config,
        )

        try:
            async for event in stream_iter:
                if await request.is_disconnected():
                    logger.info(
                        "Client disconnected during RIOT stream; aborting generation"
                    )
                    return

                if event["type"] == "chunk":
                    text = event["text"]
                    if text:
                        sent_chunks = True
                        chunk_count += 1
                        full_response.append(text)

                        yield (
                            f"data: {json.dumps({'text': text})}\n\n"
                        )
                elif event["type"] == "usage":
                    stream_usage = event.get("usage") or {}
                    context_plan = event.get("context_plan")

            if await request.is_disconnected():
                logger.info(
                    "Client disconnected before completing RIOT stream"
                )
                return

            if not sent_chunks:
                yield (
                    "event: error\n"
                    f"data: {json.dumps({'detail': 'RIOT returned an empty response.'})}\n\n"
                )
                return

            assistant_text = "".join(full_response)
            latency_ms = round((time.perf_counter() - started_at) * 1000)
            resolved_model = stream_usage.get("model_name") or settings.GEMINI_MODEL
            estimated_in = (
                context_plan.estimated_input_tokens
                if context_plan is not None
                else estimate_tokens(chat_request.message)
            )
            estimated_out = estimate_tokens(assistant_text)

            token_usage_meta = build_token_usage_metadata(
                model=resolved_model,
                estimated_input_tokens=estimated_in,
                estimated_output_tokens=estimated_out,
                actual_usage=stream_usage,
            )

            assistant_metadata = {
                "model": resolved_model,
                "provider": "gemini",
                "framework": "langchain",
                "streaming": True,
                "structured_output": False,
                "prompt_template": stream_usage.get("prompt_template") or settings.DEFAULT_PROMPT_TEMPLATE,
                "parameters_applied": stream_usage.get("parameters_applied") or {},
                "parameters_ignored": stream_usage.get("parameters_ignored") or [],
                "finish_reason": stream_usage.get("finish_reason"),
                "summary_used": bool(context_plan and context_plan.prepared_summary),
                "summary_last_message_id": summary_last_message_id,
                "recent_history_count": (
                    len(context_plan.selected_history)
                    if context_plan is not None
                    else len(history)
                ),
                "context_window": {
                    "kept_history_count": (
                        len(context_plan.selected_history)
                        if context_plan is not None
                        else len(history)
                    ),
                    "dropped_history_count": (
                        context_plan.dropped_messages_count
                        if context_plan is not None
                        else 0
                    ),
                    "summary_compressed": (
                        context_plan.summary_compressed
                        if context_plan is not None
                        else False
                    ),
                    "user_message_truncated": (
                        context_plan.user_message_truncated
                        if context_plan is not None
                        else False
                    ),
                    "max_input_tokens": settings.MAX_INPUT_TOKENS,
                    "max_output_tokens": settings.MAX_OUTPUT_TOKENS,
                },
                "chunk_count": chunk_count,
                "latency_ms": latency_ms,
                "security": {
                    "risk_level": assessment.risk_level,
                    "flags": list(assessment.flags),
                },
                **token_usage_meta,
            }

            # 5. Save completed assistant response with generation & token metadata
            saved_assistant = await save_message(
                db,
                conversation_id,
                "assistant",
                assistant_text,
                metadata=assistant_metadata,
            )
            await cache_service.invalidate_conversation(conversation_id)

            # 6. Offload summarization to the background worker if threshold is reached
            unsummarized_contents = [
                *(item["content"] for item in history),
                chat_request.message,
                assistant_text,
            ]
            summary_queued = (
                enqueue_conversation_summarization(conversation_id)
                if has_reached_summary_threshold(unsummarized_contents)
                else False
            )

            conversation_usage = await get_conversation_token_usage(
                db,
                conversation_id,
            )

            conversation_payload = json.dumps({
                "conversation_id": conversation_id,
                "assistant_message_id": saved_assistant.id,
                "metadata": assistant_metadata,
                "summary": conversation_summary,
                "summary_last_message_id": summary_last_message_id,
                "summary_queued": summary_queued,
                "conversation_usage": conversation_usage,
            })

            # 7. Send conversation ID, message metadata, and usage summary
            yield (
                "event: conversation\n"
                f"data: {conversation_payload}\n\n"
            )

            yield "data: [DONE]\n\n"

        except asyncio.CancelledError:
            logger.info("RIOT stream cancelled by client")
            raise

        except Exception as exc:
            logger.exception(
                "RIOT LangChain streaming generation failed"
            )

            try:
                await db.rollback()
            except Exception:
                pass

            yield (
                "event: error\n"
                f"data: {json.dumps({'detail': _format_error_detail(exc)})}\n\n"
            )

        finally:
            try:
                await stream_iter.aclose()
            except Exception:
                logger.debug("Error closing LangChain stream iterator", exc_info=True)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.get(
    "/api/v1/conversations",
    response_model=list[ConversationResponse],
    dependencies=[Depends(verify_api_access)],
)
@limiter.limit(settings.RATE_LIMIT_READ)
async def list_conversations(
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    return await get_all_conversations(db)


@app.get(
    "/api/v1/conversations/{conversation_id}",
    response_model=ConversationDetailResponse,
    dependencies=[Depends(verify_api_access)],
)
@limiter.limit(settings.RATE_LIMIT_READ)
async def retrieve_conversation(
    request: Request,
    conversation_id: int,
    db: AsyncSession = Depends(get_db),
):
    scope = extract_client_scope(request)
    cache_key = build_cache_key(
        "conv_detail",
        f"conv_{conversation_id}_{scope}",
        str(conversation_id),
    )
    cached = await cache_service.get_json(cache_key)
    if cached is not None:
        return cached

    conversation = await get_conversation(
        db, conversation_id
    )

    if conversation is None:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found",
        )

    messages = await get_conversation_messages(
        db, conversation_id
    )

    token_usage = summarize_conversation_token_usage(
        conversation_id=conversation.id,
        metadata_items=[
            m.metadata_ for m in messages if m.role == "assistant" and m.metadata_ is not None
        ],
        total_message_count=len(messages),
    )

    payload = {
        "id": conversation.id,
        "title": conversation.title,
        "summary": conversation.summary,
        "summary_last_message_id": conversation.summary_last_message_id,
        "created_at": conversation.created_at,
        "updated_at": conversation.updated_at,
        "messages": [
            {
                "id": m.id,
                "conversation_id": m.conversation_id,
                "role": m.role,
                "content": m.content,
                "metadata": m.metadata_,
                "created_at": m.created_at,
            }
            for m in messages
        ],
        "token_usage": token_usage,
    }
    await cache_service.set_json(cache_key, payload)
    return payload


@app.get(
    "/api/v1/conversations/{conversation_id}/usage",
    response_model=ConversationTokenUsageResponse,
    dependencies=[Depends(verify_api_access)],
)
@limiter.limit(settings.RATE_LIMIT_READ)
async def retrieve_conversation_usage(
    request: Request,
    conversation_id: int,
    db: AsyncSession = Depends(get_db),
):
    scope = extract_client_scope(request)
    cache_key = build_cache_key(
        "conv_usage",
        f"conv_{conversation_id}_{scope}",
        str(conversation_id),
    )
    cached = await cache_service.get_json(cache_key)
    if cached is not None:
        return cached

    conversation = await get_conversation(db, conversation_id)
    if conversation is None:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found",
        )

    usage = await get_conversation_token_usage(db, conversation_id)
    await cache_service.set_json(cache_key, usage)
    return usage


@app.post(
    "/api/v1/tokens/count",
    response_model=TokenCountResponse,
    dependencies=[Depends(verify_api_access)],
)
@limiter.limit(settings.RATE_LIMIT_TOKENS)
async def count_tokens_endpoint(
    request: Request,
    payload: TokenCountRequest,
):
    tiktoken_estimate = estimate_tokens(payload.text)
    target_model = payload.model or settings.GEMINI_MODEL

    if payload.use_gemini:
        result = await count_tokens_with_gemini(payload.text, model=target_model)
    else:
        result = {
            "tokens": tiktoken_estimate,
            "source": "tiktoken_estimate",
            "is_exact": False,
            "model": target_model,
        }

    return {
        **result,
        "tiktoken_estimate": tiktoken_estimate,
        "context_budget": {
            "max_input_tokens": settings.MAX_INPUT_TOKENS,
            "max_output_tokens": settings.MAX_OUTPUT_TOKENS,
            "max_user_message_tokens": settings.MAX_USER_MESSAGE_TOKENS,
        },
    }


@app.get(
    "/api/v1/security/status",
    dependencies=[Depends(verify_api_access)],
)
@limiter.limit(settings.RATE_LIMIT_READ)
async def get_security_status(request: Request):
    return {
        "environment": settings.APP_ENV,
        "auth_required": bool(settings.API_ACCESS_TOKEN),
        "prompt_injection_block_mode": settings.PROMPT_INJECTION_BLOCK_MODE,
        "max_request_chars": settings.MAX_REQUEST_CHARS,
        "rate_limits": {
            "chat": settings.RATE_LIMIT_CHAT,
            "read": settings.RATE_LIMIT_READ,
            "tokens": settings.RATE_LIMIT_TOKENS,
        },
        "cost_controls": {
            "max_conversation_cost_usd": settings.MAX_CONVERSATION_COST_USD,
            "max_input_tokens": settings.MAX_INPUT_TOKENS,
            "max_output_tokens": settings.MAX_OUTPUT_TOKENS,
        },
        "cache": cache_service.stats(),
    }


@app.get(
    "/api/v1/config/llm",
    response_model=LLMConfigInfoResponse,
    dependencies=[Depends(verify_api_access)],
)
@limiter.limit(settings.RATE_LIMIT_READ)
async def get_llm_config(request: Request):
    cache_key = build_cache_key("llm_config", "global", settings.GEMINI_MODEL)
    cached = await cache_service.get_json(cache_key)
    if cached is not None:
        return cached

    caps = get_model_capabilities(settings.GEMINI_MODEL)
    await cache_service.set_json(cache_key, caps)
    return caps


@app.post(
    "/api/v1/chat/structured",
    response_model=RIOTStructuredResponse,
    dependencies=[Depends(verify_api_access)],
)
@limiter.limit(settings.RATE_LIMIT_CHAT)
async def structured_chat(
    request: Request,
    chat_request: ChatRequest,
):
    assessment = assess_prompt_injection(chat_request.message)
    if assessment.risk_level == "high" and settings.PROMPT_INJECTION_BLOCK_MODE:
        raise HTTPException(
            status_code=400,
            detail="Request blocked by prompt-injection safety filter.",
        )

    try:
        result = await generate_structured_langchain_response(
            message=assessment.sanitized_text,
            prompt_template=chat_request.prompt_template,
            generation_config=chat_request.generation_config,
        )
        return result["data"]

    except Exception:
        logger.exception("Structured response generation failed")
        raise HTTPException(
            status_code=502,
            detail="RIOT could not generate a valid structured response.",
        )


@app.post(
    "/api/v1/chat/structured/detailed",
    response_model=StructuredChatDetailedResponse,
    dependencies=[Depends(verify_api_access)],
)
@limiter.limit(settings.RATE_LIMIT_CHAT)
async def structured_chat_detailed(
    request: Request,
    chat_request: ChatRequest,
    db: AsyncSession = Depends(get_db),
):
    started_at = time.perf_counter()

    assessment = assess_prompt_injection(chat_request.message)
    if assessment.risk_level == "high" and settings.PROMPT_INJECTION_BLOCK_MODE:
        raise HTTPException(
            status_code=400,
            detail="Request blocked by prompt-injection safety filter.",
        )
    safe_user_message = assessment.sanitized_text

    if chat_request.conversation_id is None:
        conversation = await create_conversation(
            db,
            title=safe_user_message[:30],
        )
    else:
        conversation = await get_conversation(db, chat_request.conversation_id)
        if conversation is None:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found",
            )

        if settings.MAX_CONVERSATION_COST_USD is not None:
            current_usage = await get_conversation_token_usage(db, conversation.id)
            if current_usage["total_cost_usd"] >= settings.MAX_CONVERSATION_COST_USD:
                raise HTTPException(
                    status_code=402,
                    detail="Conversation cost limit reached. Start a new chat or raise MAX_CONVERSATION_COST_USD.",
                )

    conversation_id = conversation.id
    conversation_summary = conversation.summary
    summary_last_message_id = conversation.summary_last_message_id

    unsummarized_messages = await get_unsummarized_messages(
        db,
        conversation_id,
        summary_last_message_id,
    )
    history = [
        {"role": msg.role, "content": msg.content}
        for msg in unsummarized_messages
    ]

    await save_message(db, conversation_id, "user", safe_user_message)
    await cache_service.invalidate_conversation(conversation_id)

    try:
        result = await generate_structured_langchain_response(
            message=safe_user_message,
            history=history,
            summary=conversation_summary,
            prompt_template=chat_request.prompt_template,
            generation_config=chat_request.generation_config,
        )
    except Exception as exc:
        logger.exception("Detailed structured response generation failed")
        raise HTTPException(
            status_code=502,
            detail=_format_error_detail(exc),
        ) from exc

    validated: RIOTStructuredResponse = result["data"]
    telemetry = result["telemetry"]
    context_plan = result["context_plan"]
    latency_ms = round((time.perf_counter() - started_at) * 1000)

    assistant_metadata = {
        "model": telemetry.get("model_name") or settings.GEMINI_MODEL,
        "provider": "gemini",
        "framework": "langchain",
        "streaming": False,
        "structured_output": True,
        "structured_data": validated.model_dump(),
        "prompt_template": result["prompt_template"],
        "parameters_applied": result["parameters_applied"],
        "parameters_ignored": result["parameters_ignored"],
        "validation_attempts": result["validation_attempts"],
        "finish_reason": telemetry.get("finish_reason"),
        "summary_used": bool(context_plan.prepared_summary),
        "summary_last_message_id": summary_last_message_id,
        "recent_history_count": len(context_plan.selected_history),
        "context_window": {
            "kept_history_count": len(context_plan.selected_history),
            "dropped_history_count": context_plan.dropped_messages_count,
            "summary_compressed": context_plan.summary_compressed,
            "user_message_truncated": context_plan.user_message_truncated,
            "max_input_tokens": settings.MAX_INPUT_TOKENS,
            "max_output_tokens": settings.STRUCTURED_MAX_OUTPUT_TOKENS,
        },
        "latency_ms": latency_ms,
        **result["token_metadata"],
    }

    saved_assistant = await save_message(
        db,
        conversation_id,
        "assistant",
        validated.answer,
        metadata=assistant_metadata,
    )

    unsummarized_contents = [
        *(item["content"] for item in history),
        chat_request.message,
        validated.answer,
    ]
    if has_reached_summary_threshold(unsummarized_contents):
        enqueue_conversation_summarization(conversation_id)

    conversation_usage = await get_conversation_token_usage(db, conversation_id)

    return {
        "data": validated,
        "conversation_id": conversation_id,
        "assistant_message_id": saved_assistant.id,
        "metadata": assistant_metadata,
        "conversation_usage": conversation_usage,
    }