
import asyncio
import json
import logging

from fastapi import FastAPI, Request, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from google.genai import errors

from app.schemas.chat import RIOTStructuredResponse
from app.services.llm_service import generate_structured_response

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

limiter = Limiter(key_func=get_remote_address)

from app.schemas.chat import (
    ConversationResponse,
    ConversationDetailResponse,
)

from app.services.conversation_service import (
    get_all_conversations,
    get_conversation_messages,
)


from app.core.database import get_db
from app.schemas.chat import ChatRequest
from app.services.llm_service import generate_response_stream
from app.services.conversation_service import (
    create_conversation,
    get_conversation,
    save_message,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RIOT AI Assistant",
    description="Full-stack AI application powered by Gemini",
    version="1.0.0",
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
    # Create or retrieve conversation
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

    # Save user message
    await save_message(
        db,
        conversation_id,
        "user",
        chat_request.message,
    )

    async def event_generator():
        sent_chunks = False
        full_response = []

        try:
            async for text in generate_response_stream(
                chat_request.message
            ):
                if await request.is_disconnected():
                    logger.info("Client disconnected during RIOT stream")
                    return

                if text:
                    sent_chunks = True
                    full_response.append(text)

                    yield (
                        f"data: {json.dumps({'text': text})}\n\n"
                    )

            if not sent_chunks:
                yield (
                    "event: error\n"
                    f"data: {json.dumps({'detail': 'RIOT returned an empty response.'})}\n\n"
                )
                return

            # Save assistant response
            await save_message(
                db,
                conversation_id,
                "assistant",
                "".join(full_response),
            )

            # Send conversation ID
            yield (
                "event: conversation\n"
                f"data: {json.dumps({'conversation_id': conversation_id})}\n\n"
            )

            yield "data: [DONE]\n\n"

        except asyncio.CancelledError:
            logger.info("RIOT stream cancelled by client")
            raise

        except Exception as exc:
            logger.exception("RIOT streaming generation failed")

            yield (
                "event: error\n"
                f"data: {json.dumps({'detail': _format_error_detail(exc)})}\n\n"
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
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

    return {
        "id": conversation.id,
        "title": conversation.title,
        "created_at": conversation.created_at,
        "updated_at": conversation.updated_at,
        "messages": messages,
    }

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
        result = await generate_structured_response(
            chat_request.message
        )
        return result

    except Exception:
        logger.exception("Structured response generation failed")
        raise HTTPException(
            status_code=502,
            detail="RIOT could not generate a valid structured response.",
        )