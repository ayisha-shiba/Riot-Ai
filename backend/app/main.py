
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.schemas.chat import ChatRequest, ChatResponse
from app.services.llm_service import generate_response
from app.core.config import settings


app = FastAPI(
    title="RIOT AI Assistant",
    description="Full-stack AI application powered by Gemini",
    version="1.0.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "Welcome to RIOT AI Assistant"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):

    try:
        reply = await generate_response(request.message)

        return ChatResponse(
            reply=reply,
            model=settings.GEMINI_MODEL
        )

    except Exception as exc:
        print(f"Gemini API Error: {type(exc).__name__}: {exc}")

        raise HTTPException(
            status_code=502,
            detail="RIOT could not communicate with the AI provider."
        ) from exc
