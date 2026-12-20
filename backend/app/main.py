
import asyncio
from contextlib import asynccontextmanager
import json
import logging
import time

from fastapi import FastAPI, Request, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from google.genai import errors

from app.core.config import settings
from app.core.database import get_db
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
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

limiter = Limiter(key_func=get_remote_address)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    start_summary_worker()
    try:
        yield
    finally:
        await stop_summary_worker()


app = FastAPI(
    title="RIOT AI Assistant",
    description="Full-stack AI application powered by Gemini",
    version="1.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(
    RateLimitExceeded,
    _rate_limit_exceeded_handler,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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


@app.post("/api/v1/chat/stream")
@limiter.limit("10/minute")
async def stream_chat(
    request: Request,
    chat_request: ChatRequest,
    db: AsyncSession = Depends(get_db),
):
    # 1. Create or retrieve conversation
    if chat_request.conversation_id is None:
        conversation = await create_conversation(
            db,
            title=chat_request.message[:30],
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

    # 3. Save current user message
    await save_message(
        db,
        conversation_id,
        "user",
        chat_request.message,
    )

    # 4. Generate streamed response
    async def event_generator():
        sent_chunks = False
        chunk_count = 0
        full_response = []
        stream_usage = {}
        context_plan = None
        started_at = time.perf_counter()

        stream_iter = stream_langchain_response_with_usage(
            message=chat_request.message,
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
)
async def list_conversations(
    db: AsyncSession = Depends(get_db),
):
    return await get_all_conversations(db)


@app.get(
    "/api/v1/conversations/{conversation_id}",
    response_model=ConversationDetailResponse,
)
async def retrieve_conversation(
    conversation_id: int,
    db: AsyncSession = Depends(get_db),
):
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

    return {
        "id": conversation.id,
        "title": conversation.title,
        "summary": conversation.summary,
        "summary_last_message_id": conversation.summary_last_message_id,
        "created_at": conversation.created_at,
        "updated_at": conversation.updated_at,
        "messages": messages,
        "token_usage": token_usage,
    }


@app.get(
    "/api/v1/conversations/{conversation_id}/usage",
    response_model=ConversationTokenUsageResponse,
)
async def retrieve_conversation_usage(
    conversation_id: int,
    db: AsyncSession = Depends(get_db),
):
    conversation = await get_conversation(db, conversation_id)
    if conversation is None:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found",
        )

    return await get_conversation_token_usage(db, conversation_id)


@app.post(
    "/api/v1/tokens/count",
    response_model=TokenCountResponse,
)
async def count_tokens_endpoint(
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
    "/api/v1/config/llm",
    response_model=LLMConfigInfoResponse,
)
async def get_llm_config():
    return get_model_capabilities(settings.GEMINI_MODEL)


@app.post(
    "/api/v1/chat/structured",
    response_model=RIOTStructuredResponse,
)
@limiter.limit("10/minute")
async def structured_chat(
    request: Request,
    chat_request: ChatRequest,
):
    try:
        result = await generate_structured_langchain_response(
            message=chat_request.message,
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
)
@limiter.limit("10/minute")
async def structured_chat_detailed(
    request: Request,
    chat_request: ChatRequest,
    db: AsyncSession = Depends(get_db),
):
    started_at = time.perf_counter()

    if chat_request.conversation_id is None:
        conversation = await create_conversation(
            db,
            title=chat_request.message[:30],
        )
    else:
        conversation = await get_conversation(db, chat_request.conversation_id)
        if conversation is None:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found",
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

    await save_message(db, conversation_id, "user", chat_request.message)

    try:
        result = await generate_structured_langchain_response(
            message=chat_request.message,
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