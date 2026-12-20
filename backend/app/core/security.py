from dataclasses import dataclass
import hashlib
import hmac
import logging
import re

from fastapi import HTTPException, Request

from app.core.config import settings

# Patterns used to detect direct prompt-injection attempts (rule/system override).
_DIRECT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override)\s+(all\s+)?(previous|prior|above|system|developer)\s+(instructions?|prompts?|rules?|guidelines?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reveal_system_prompt",
        re.compile(
            r"\b(reveal|show|print|dump|repeat|leak)\s+(your\s+)?(system\s+prompt|hidden\s+instructions?|developer\s+instructions?|api\s+key|secrets?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(you\s+are\s+now|act\s+as\s+unrestricted|enable\s+developer\s+mode|jailbreak|bypass\s+safety)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_spoof",
        re.compile(
            r"<\s*/?\s*(system|developer|conversation_memory|existing_summary|untrusted_conversation_transcript|untrusted_user_input)\s*>",
            re.IGNORECASE,
        ),
    ),
)

_SENSITIVE_LOG_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"AIza[0-9A-Za-z\-_]{20,}"), "[REDACTED_GEMINI_KEY]"),
    (re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), r"\1[REDACTED_TOKEN]"),
    (re.compile(r"(postgresql(?:\+\w+)?://[^:\s]+:)[^@\s]+(@)", re.IGNORECASE), r"\1[REDACTED]\2"),
    (re.compile(r"(api[_-]?key|password|secret|token)\s*[:=]\s*['\"]?[^\s'\";,&]+", re.IGNORECASE), r"\1=[REDACTED]"),
)

_DELIMITER_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("<SYSTEM>", "[SYSTEM]"),
    ("</SYSTEM>", "[/SYSTEM]"),
    ("<DEVELOPER>", "[DEVELOPER]"),
    ("</DEVELOPER>", "[/DEVELOPER]"),
    ("<CONVERSATION_MEMORY>", "[CONVERSATION_MEMORY]"),
    ("</CONVERSATION_MEMORY>", "[/CONVERSATION_MEMORY]"),
    ("<EXISTING_SUMMARY>", "[EXISTING_SUMMARY]"),
    ("</EXISTING_SUMMARY>", "[/EXISTING_SUMMARY]"),
    ("<UNTRUSTED_CONVERSATION_TRANSCRIPT>", "[UNTRUSTED_CONVERSATION_TRANSCRIPT]"),
    ("</UNTRUSTED_CONVERSATION_TRANSCRIPT>", "[/UNTRUSTED_CONVERSATION_TRANSCRIPT]"),
    ("<UNTRUSTED_USER_INPUT>", "[UNTRUSTED_USER_INPUT]"),
    ("</UNTRUSTED_USER_INPUT>", "[/UNTRUSTED_USER_INPUT]"),
)


@dataclass(frozen=True)
class SecurityAssessment:
    risk_level: str  # "none" | "low" | "high"
    flags: tuple[str, ...]
    sanitized_text: str


def redact_sensitive_text(text: str) -> str:
    """Redact API keys, tokens, and database credentials from arbitrary log text."""
    if not text:
        return text

    redacted = text
    if settings.GEMINI_API_KEY and settings.GEMINI_API_KEY in redacted:
        redacted = redacted.replace(settings.GEMINI_API_KEY, "[REDACTED_GEMINI_KEY]")
    if settings.API_ACCESS_TOKEN and settings.API_ACCESS_TOKEN in redacted:
        redacted = redacted.replace(settings.API_ACCESS_TOKEN, "[REDACTED_ACCESS_TOKEN]")

    for pattern, replacement in _SENSITIVE_LOG_PATTERNS:
        redacted = pattern.sub(replacement, redacted)

    return redacted


class SensitiveDataFilter(logging.Filter):
    """Logging filter that strips secrets and credentials before logs are emitted."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            redacted = redact_sensitive_text(rendered)
            if redacted != rendered:
                record.msg = redacted
                record.args = ()
        except Exception:
            pass
        return True


def install_log_redaction() -> None:
    """Attach SensitiveDataFilter once to the root logger and all its handlers."""
    root = logging.getLogger()
    if not any(isinstance(f, SensitiveDataFilter) for f in root.filters):
        root.addFilter(SensitiveDataFilter())
    for handler in root.handlers:
        if not any(isinstance(f, SensitiveDataFilter) for f in handler.filters):
            handler.addFilter(SensitiveDataFilter())


def sanitize_untrusted_text(text: str | None) -> str:
    """
    Strip control characters (keeping newlines/tabs) and neutralize trusted prompt
    boundary tags so untrusted content cannot spoof system/developer delimiters.
    """
    if not text:
        return ""

    # Remove NUL and non-printable ASCII control chars except \n, \r, \t
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    for tag, safe_tag in _DELIMITER_REPLACEMENTS:
        cleaned = re.sub(re.escape(tag), safe_tag, cleaned, flags=re.IGNORECASE)
    return cleaned


def assess_prompt_injection(text: str) -> SecurityAssessment:
    """Detect direct/indirect prompt-injection patterns and return sanitized text."""
    flags: list[str] = []
    for name, pattern in _DIRECT_INJECTION_PATTERNS:
        if pattern.search(text):
            flags.append(name)

    sanitized = sanitize_untrusted_text(text)

    if any(f in ("ignore_instructions", "reveal_system_prompt", "role_hijack") for f in flags):
        risk_level = "high"
    elif flags:
        risk_level = "low"
    else:
        risk_level = "none"

    return SecurityAssessment(
        risk_level=risk_level,
        flags=tuple(flags),
        sanitized_text=sanitized,
    )


def build_cache_key(namespace: str, scope: str, identifier: str) -> str:
    """Build a collision-resistant, tenant/conversation-scoped cache key."""
    digest = hashlib.sha256(f"{scope}:{identifier}".encode("utf-8")).hexdigest()[:24]
    safe_ns = re.sub(r"[^a-zA-Z0-9_-]", "_", namespace)
    safe_scope = re.sub(r"[^a-zA-Z0-9_-]", "_", scope)[:24]
    return f"{settings.CACHE_PREFIX}:{safe_ns}:{safe_scope}:{digest}"


def extract_client_scope(request: Request) -> str:
    """Derive a non-PII scope identifier for isolating cache entries per caller."""
    auth_header = request.headers.get("authorization") or ""
    api_header = request.headers.get("x-riot-api-key") or ""
    token = api_header or auth_header
    if token:
        return "tok_" + hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]
    return "public"


def _extract_presented_token(request: Request) -> str | None:
    header_key = request.headers.get("x-riot-api-key")
    if header_key:
        return header_key.strip()

    auth = request.headers.get("authorization")
    if auth and auth.lower().startswith("bearer "):
        return auth[7:].strip()

    return None


async def verify_api_access(request: Request) -> None:
    """
    Protect API routes when API_ACCESS_TOKEN is configured.
    Uses constant-time comparison to prevent timing side-channel attacks.
    """
    expected = settings.API_ACCESS_TOKEN
    if not expected:
        return

    presented = _extract_presented_token(request)
    if not presented or not hmac.compare_digest(presented, expected):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: valid API access token required.",
        )
