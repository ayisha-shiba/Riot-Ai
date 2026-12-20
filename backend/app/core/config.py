
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Locate backend/.env regardless of the current working directory
BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    GEMINI_API_KEY: str
    GEMINI_MODEL: str = "gemini-3.5-flash"
    DATABASE_URL: str
    DB_ECHO: bool = False

    # Production security & access control
    APP_ENV: str = "development"
    CORS_ORIGINS: list[str] = ["http://localhost:5173"]
    API_ACCESS_TOKEN: str | None = None
    PROMPT_INJECTION_BLOCK_MODE: bool = False
    MAX_REQUEST_CHARS: int = 40_000

    # Rate limiting & API cost controls
    RATE_LIMIT_CHAT: str = "10/minute"
    RATE_LIMIT_READ: str = "60/minute"
    RATE_LIMIT_TOKENS: str = "30/minute"
    MAX_CONVERSATION_COST_USD: float | None = None

    # Redis caching (graceful TTL in-memory fallback when Redis is unavailable)
    REDIS_URL: str | None = "redis://localhost:6379/0"
    CACHE_ENABLED: bool = True
    CACHE_TTL_SECONDS: int = 300
    CACHE_PREFIX: str = "riot"

    # Long-term conversational memory / summarization thresholds
    SUMMARY_ENABLED: bool = True
    SUMMARY_TRIGGER_MESSAGE_COUNT: int = 10
    SUMMARY_KEEP_RECENT_MESSAGES: int = 4
    SUMMARY_TRIGGER_TOKEN_COUNT: int = 3000
    SUMMARY_MAX_OUTPUT_TOKENS: int = 512

    # Token economics & context window budgets
    MAX_INPUT_TOKENS: int = 12_000
    MAX_OUTPUT_TOKENS: int = 1_024
    MAX_USER_MESSAGE_TOKENS: int = 4_000
    MAX_SUMMARY_TOKENS: int = 1_000
    COMPRESSION_TRIGGER_TOKENS: int = 1_200

    # LLM engineering defaults & retry policy
    DEFAULT_PROMPT_TEMPLATE: str = "general"
    DEFAULT_TEMPERATURE: float | None = None
    DEFAULT_TOP_P: float | None = None
    DEFAULT_TOP_K: int | None = None
    DEFAULT_SEED: int | None = None
    LLM_MAX_RETRIES: int = 2
    LLM_TIMEOUT_SECONDS: float = 45.0
    STRUCTURED_MAX_OUTPUT_TOKENS: int = 1_024
    STRUCTURED_PARSE_RETRIES: int = 1

    # Configurable pricing in USD per 1M tokens (input / output)
    MODEL_PRICING_PER_MILLION: dict[str, dict[str, float]] = {
        "gemini-3.5-flash": {"input": 0.30, "output": 2.50},
        "gemini-3.5-flash-lite": {"input": 0.10, "output": 0.40},
        "gemini-3.6-flash": {"input": 0.30, "output": 2.50},
        "gemini-3.7-flash": {"input": 0.30, "output": 2.50},
        "gemini-3.8-flash": {"input": 0.30, "output": 2.50},
        "gemini-3.1-flash-lite": {"input": 0.10, "output": 0.40},
        "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
        "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    }
    DEFAULT_INPUT_COST_PER_MILLION: float = 0.30
    DEFAULT_OUTPUT_COST_PER_MILLION: float = 2.50

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
