from datetime import datetime
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class GenerationConfig(BaseModel):
    prompt_template: str | None = Field(default=None, max_length=40)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1, le=100)
    seed: int | None = Field(default=None)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    max_output_tokens: int | None = Field(default=None, ge=16, le=4096)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=40000)
    conversation_id: int | None = None
    prompt_template: str | None = Field(default=None, max_length=40)
    generation_config: GenerationConfig | None = None


class ChatResponse(BaseModel):
    reply: str
    model: str


class MessageResponse(BaseModel):
    id: int
    conversation_id: int
    role: str
    content: str
    metadata: dict[str, Any] | None = Field(
        default=None,
        validation_alias=AliasChoices("metadata_", "metadata"),
    )
    created_at: datetime

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)


class ConversationResponse(BaseModel):
    id: int
    title: str | None
    summary: str | None = None
    summary_last_message_id: int | None = None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ContextBudgetResponse(BaseModel):
    max_input_tokens: int
    max_output_tokens: int
    max_user_message_tokens: int


class ConversationTokenUsageResponse(BaseModel):
    conversation_id: int
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    actual_input_tokens: int
    actual_output_tokens: int
    estimated_input_tokens: int
    estimated_output_tokens: int
    exact_turns: int
    estimated_turns: int
    message_count: int
    total_cost_usd: float
    latest_model: str | None = None
    latest_usage_source: str | None = None
    context_budget: ContextBudgetResponse


class ConversationDetailResponse(ConversationResponse):
    messages: list[MessageResponse]
    token_usage: ConversationTokenUsageResponse | None = None


class TokenCountRequest(BaseModel):
    text: str = Field(min_length=1, max_length=40000)
    use_gemini: bool = False
    model: str | None = None


class TokenCountResponse(BaseModel):
    tokens: int
    source: str
    is_exact: bool
    model: str
    tiktoken_estimate: int
    context_budget: ContextBudgetResponse


class RIOTStructuredResponse(BaseModel):
    answer: str = Field(
        description="The main answer to the user's question in Markdown"
    )
    summary: str = Field(
        description="A short one-to-two sentence summary of the answer"
    )
    suggestions: list[str] = Field(
        description="Up to 3 concise, useful follow-up questions or suggestions"
    )
    confidence: Literal["high", "medium", "low"] | None = Field(
        default=None,
        description="Qualitative confidence level in the accuracy of the answer",
    )
    limitations: list[str] = Field(
        default_factory=list,
        description="Any uncertainties, assumptions, or missing context affecting the answer",
    )

    model_config = ConfigDict(extra="forbid")


class StructuredChatDetailedResponse(BaseModel):
    data: RIOTStructuredResponse
    conversation_id: int | None = None
    assistant_message_id: int | None = None
    metadata: dict[str, Any]
    conversation_usage: ConversationTokenUsageResponse | None = None


class PromptTemplateInfo(BaseModel):
    id: str
    name: str
    description: str


class LLMConfigInfoResponse(BaseModel):
    model: str
    provider: str
    default_prompt_template: str
    supported_parameters: dict[str, bool]
    ignored_parameters: list[str]
    unsupported_parameters: list[str]
    notes: list[str]
    prompt_templates: list[PromptTemplateInfo]
