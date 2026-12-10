import asyncio
import json
import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from google.genai import errors

from app.schemas.chat import ChatRequest
from app.services.llm_service import generate_response_stream


# Logging configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# FastAPI application
app = FastAPI(
    title="RIOT AI Assistant",
    description="Full-stack AI application powered by Gemini",
    version="1.0.0"
)


# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _format_error_detail(exc: Exception) -> str:
    """Return a clear, user-safe error message without leaking secrets."""
    if isinstance(exc, errors.APIError):
        if exc.code in (429, 503, 504):
            return "RIOT AI is currently experiencing high demand. Please try again in a moment."
        if exc.code in (401, 403):
            return "RIOT AI authentication failed. Please check the backend API key."
        if exc.code == 400:
            return "RIOT AI rejected the request configuration."
    return "RIOT encountered an error generating the response."


# Root endpoint
@app.get("/")
async def home():
    return {
        "message": "Welcome to RIOT AI Assistant"
    }


# Health check
@app.get("/health")
async def health_check():
    return {
        "status": "healthy"
    }


# Streaming chat endpoint
@app.post("/api/v1/chat/stream")
async def stream_chat(request: ChatRequest, raw_request: Request):

    async def event_generator():
        sent_chunks = False
        try:
            # Generate response using Gemini streaming
            async for text in generate_response_stream(
                request.message
            ):
                if await raw_request.is_disconnected():
                    logger.info("Client disconnected during RIOT stream")
                    return

                if text:
                    sent_chunks = True
                    # Send each chunk immediately
                    event_data = json.dumps(
                        {"text": text}
                    )

                    yield f"data: {event_data}\n\n"

            if not sent_chunks:
                error_data = {
                    "detail": "RIOT returned an empty response. Please try again."
                }
                yield (
                    f"event: error\n"
                    f"data: {json.dumps(error_data)}\n\n"
                )
                return

            # Signal completion
            yield "data: [DONE]\n\n"

        except asyncio.CancelledError:
            logger.info("RIOT stream cancelled by client")
            raise
        except Exception as exc:
            # Log the complete error in backend terminal
            logger.exception("RIOT streaming generation failed")

            # Send error event to frontend
            error_data = {
                "detail": _format_error_detail(exc)
            }

            yield (
                f"event: error\n"
                f"data: {json.dumps(error_data)}\n\n"
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )
