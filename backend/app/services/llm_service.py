from google import genai

from google.genai import types

from app.core.config import settings
from app.services.prompt_service import RIOT_SYSTEM_PROMPT


client = genai.Client(
    api_key=settings.GEMINI_API_KEY
)


async def generate_response(message: str):

    response = await client.aio.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=message,
        config=types.GenerateContentConfig(
            system_instruction=RIOT_SYSTEM_PROMPT,
            max_output_tokens=500,
            temperature=0.7
        )
    )

    return response.text