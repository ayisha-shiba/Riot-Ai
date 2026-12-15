import logging

from google import genai
from google.genai import errors, types

from app.core.config import settings
from app.services.prompt_service import RIOT_SYSTEM_PROMPT

from app.schemas.chat import RIOTStructuredResponse

logger = logging.getLogger(__name__)

FALLBACK_FLASH_MODELS = (
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
)

client = genai.Client(
    api_key=settings.GEMINI_API_KEY,
    http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(attempts=1),
    ),
)


def _candidate_models() -> list[str]:
    """Return configured primary model followed by unique fallback Flash models."""
    candidates = [settings.GEMINI_MODEL, *FALLBACK_FLASH_MODELS]
    return list(dict.fromkeys(m.strip() for m in candidates if m and m.strip()))


def _build_config(thinking_level: types.ThinkingLevel | None) -> types.GenerateContentConfig:
    """Build low-latency Gemini generation config."""
    config_kwargs = {
        "system_instruction": RIOT_SYSTEM_PROMPT,
        "max_output_tokens": 1024,
    }
    if thinking_level is not None:
        config_kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_level=thinking_level
        )
    return types.GenerateContentConfig(**config_kwargs)


async def _stream_with_model(model_name: str, message: str):
    """Stream text chunks for a single model, adapting thinking level if unsupported."""
    for thinking_level in (types.ThinkingLevel.MINIMAL, types.ThinkingLevel.LOW, None):
        try:
            stream = await client.aio.models.generate_content_stream(
                model=model_name,
                contents=message,
                config=_build_config(thinking_level),
            )
            async for chunk in stream:
                if chunk.text:
                    yield chunk.text
            return
        except errors.ClientError as exc:
            # Retry with a broader thinking level only if the current one is rejected
            if exc.code == 400 and "thinking" in str(exc).lower() and thinking_level is not None:
                logger.warning(
                    "Model %s rejected thinking level %s; retrying lower/default setting",
                    model_name,
                    thinking_level.name,
                )
                continue
            raise


async def generate_response_stream(message: str):
    """Stream response chunks from Gemini with fast fallback before first chunk."""
    last_error: Exception | None = None

    for model_name in _candidate_models():
        yielded_any = False
        try:
            async for text in _stream_with_model(model_name, message):
                yielded_any = True
                yield text
            if yielded_any:
                return
            logger.warning("Model %s completed stream with no text output", model_name)
        except errors.APIError as exc:
            last_error = exc
            if yielded_any:
                # Never switch models mid-stream to avoid corrupted/duplicated text
                raise
            if exc.code in (404, 429, 500, 503, 504):
                logger.warning(
                    "Model %s unavailable (%s); trying next Flash model",
                    model_name,
                    exc.code,
                )
                continue
            raise

    if last_error is not None:
        raise last_error
    raise RuntimeError("Gemini returned an empty response")


async def generate_structured_response(
    message: str,
) -> RIOTStructuredResponse:

    response_schema = {
        "type": "OBJECT",
        "properties": {
            "answer": {
                "type": "STRING",
                "description": "The main answer to the user's question",
            },
            "summary": {
                "type": "STRING",
                "description": "A short summary of the answer",
            },
            "suggestions": {
                "type": "ARRAY",
                "items": {
                    "type": "STRING",
                },
                "description": "Useful follow-up suggestions",
            },
        },
        "required": ["answer", "summary", "suggestions"],
    }

    response = await client.aio.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=message,
        config=types.GenerateContentConfig(
            system_instruction=RIOT_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=response_schema,
            max_output_tokens=1024,
        ),
    )

    if not response.text:
        raise ValueError("Gemini returned an empty structured response")

    return RIOTStructuredResponse.model_validate_json(response.text)