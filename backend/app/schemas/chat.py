
from datetime import datetime

from pydantic import BaseModel, Field, ConfigDict


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: int | None = None


class ChatResponse(BaseModel):
    reply: str
    model: str


class MessageResponse(BaseModel):
    id: int
    conversation_id: int
    role: str
    content: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ConversationResponse(BaseModel):
    id: int
    title: str | None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ConversationDetailResponse(ConversationResponse):
    messages: list[MessageResponse]


class RIOTStructuredResponse(BaseModel):
    answer: str = Field(
        description="The main answer to the user's question"
    )
    summary: str = Field(
        description="A short summary of the answer"
    )
    suggestions: list[str] = Field(
        description="Useful follow-up suggestions"
    )

    model_config = ConfigDict(extra="forbid")