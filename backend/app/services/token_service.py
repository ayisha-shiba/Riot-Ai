from dataclasses import dataclass
import logging
import re
from typing import Any

from google import genai
import tiktoken

from app.core.config import settings
from app.services.prompt_service import RIOT_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

# Backward-compatible module constants synced with Settings defaults
MAX_INPUT_TOKENS = settings.MAX_INPUT_TOKENS
MAX_OUTPUT_TOKENS = settings.MAX_OUTPUT_TOKENS
MESSAGE_FRAMING_TOKENS = 4

try:
    encoding = tiktoken.encoding_for_model("gpt-4o")
except KeyError:
    encoding = tiktoken.get_encoding("cl100k_base")

_gemini_count_client: genai.Client | None = None


def _get_gemini_count_client() -> genai.Client:
    """Lazily reuse a Gemini client for count_tokens calls."""
    global _gemini_count_client
    if _gemini_count_client is None:
        _gemini_count_client = genai.Client(api_key=settings.GEMINI_API_KEY)
    return _gemini_count_client


@dataclass
class ContextWindowPlan:
    selected_history: list[dict[str, Any]]
    prepared_message: str
    prepared_summary: str | None
    system_tokens: int
    summary_tokens: int
    history_tokens: int
    user_message_tokens: int
    estimated_input_tokens: int
    remaining_budget: int
    dropped_messages_count: int
    user_message_truncated: bool
    summary_compressed: bool


def get_token_budgets(
    max_input_tokens: int | None = None,
    max_output_tokens: int | None = None,
) -> tuple[int, int]:
    """Return active (input_budget, output_budget) using settings with optional overrides."""
    input_budget = (
        max_input_tokens if max_input_tokens is not None else settings.MAX_INPUT_TOKENS
    )
    output_budget = (
        max_output_tokens if max_output_tokens is not None else settings.MAX_OUTPUT_TOKENS
    )
    return max(1, input_budget), max(1, output_budget)


def estimate_tokens(text: str | None) -> int:
    """Estimate token count for plain text using tiktoken."""
    if not text:
        return 0
    return len(encoding.encode(text))


def estimate_message_tokens(role: str, content: str | None) -> int:
    """Estimate tokens for a chat turn including role/framing overhead."""
    return estimate_tokens(role) + estimate_tokens(content) + MESSAGE_FRAMING_TOKENS


def compress_text(text: str) -> str:
    """
    Lightweight lossless-intent prompt compression:
    collapses redundant blank lines and repeated spaces outside fenced code blocks.
    """
    if not text:
        return ""

    segments = re.split(r"(```[\s\S]*?```)", text)
    compressed_segments: list[str] = []

    for idx, segment in enumerate(segments):
        if idx % 2 == 1:
            # Preserve code blocks verbatim
            compressed_segments.append(segment)
        else:
            cleaned = re.sub(r"[ \t]+\n", "\n", segment)
            cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
            cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
            compressed_segments.append(cleaned)

    return "".join(compressed_segments).strip()


def truncate_to_token_limit(text: str, max_tokens: int, suffix: str = "") -> tuple[str, bool]:
    """Truncate text cleanly at tiktoken boundaries to fit within max_tokens."""
    if max_tokens <= 0:
        return "", bool(text)

    tokens = encoding.encode(text)
    if len(tokens) <= max_tokens:
        return text, False

    suffix_tokens = encoding.encode(suffix) if suffix else []
    if len(suffix_tokens) >= max_tokens:
        trimmed = encoding.decode(tokens[:max_tokens])
        return trimmed, True

    keep_count = max_tokens - len(suffix_tokens)
    head_count = max(1, int(keep_count * 0.75))
    tail_count = max(0, keep_count - head_count)

    if tail_count > 0:
        kept_text = (
            encoding.decode(tokens[:head_count])
            + suffix
            + encoding.decode(tokens[-tail_count:])
        )
    else:
        kept_text = encoding.decode(tokens[:keep_count]) + suffix

    return kept_text, True


def prepare_user_message(
    message: str,
    available_tokens: int,
) -> tuple[str, bool, int, int]:
    """
    Compress and if necessary truncate an oversized user message to fit within
    both MAX_USER_MESSAGE_TOKENS and the remaining input budget.
    Returns (prepared_message, was_truncated, original_tokens, final_tokens).
    """
    original_tokens = estimate_tokens(message)
    allowed_tokens = max(
        16,
        min(settings.MAX_USER_MESSAGE_TOKENS, available_tokens),
    )

    if original_tokens <= allowed_tokens:
        return message, False, original_tokens, original_tokens

    compressed = compress_text(message)
    compressed_tokens = estimate_tokens(compressed)
    if compressed_tokens <= allowed_tokens:
        return compressed, False, original_tokens, compressed_tokens

    truncated, was_truncated = truncate_to_token_limit(
        compressed,
        allowed_tokens,
        suffix="\n\n[... truncated to fit token budget ...]\n\n",
    )
    return truncated, was_truncated, original_tokens, estimate_tokens(truncated)


def prepare_summary_for_context(
    summary: str | None,
    max_summary_tokens: int,
) -> tuple[str | None, bool]:
    """Compress or trim stored conversation summary if it exceeds budget."""
    if not summary or not summary.strip():
        return None, False

    cleaned = summary.strip()
    if estimate_tokens(cleaned) <= max_summary_tokens and (
        estimate_tokens(cleaned) < settings.COMPRESSION_TRIGGER_TOKENS
    ):
        return cleaned, False

    compressed = compress_text(cleaned)
    compressed_flag = compressed != cleaned

    if estimate_tokens(compressed) <= max_summary_tokens:
        return compressed, compressed_flag

    trimmed, was_trimmed = truncate_to_token_limit(
        compressed,
        max_summary_tokens,
        suffix=" [...]",
    )
    return trimmed, (compressed_flag or was_trimmed)


def group_message_pairs(history: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """
    Group chronological history into complete (user, assistant) pairs so trimming
    never leaves an orphaned assistant response without its user prompt.
    """
    groups: list[list[dict[str, Any]]] = []
    idx = 0
    total = len(history)

    while idx < total:
        current = history[idx]
        role = current.get("role", "")

        if (
            role in ("user", "human")
            and idx + 1 < total
            and history[idx + 1].get("role", "") in ("assistant", "ai")
        ):
            groups.append([current, history[idx + 1]])
            idx += 2
        else:
            groups.append([current])
            idx += 1

    return groups


def build_context_plan(
    history: list[dict[str, Any]],
    current_message: str,
    summary: str | None = None,
    max_input_tokens: int | None = None,
    max_output_tokens: int | None = None,
) -> ContextWindowPlan:
    """
    Build a dynamic sliding context window reserving tokens for:
    1. System prompt
    2. Optional stored conversation summary (compressed if oversized)
    3. Current user message (compressed/truncated if oversized)
    4. Reserved output tokens
    While preserving complete user-assistant pairs from newest to oldest.
    """
    input_budget, output_budget = get_token_budgets(
        max_input_tokens=max_input_tokens,
        max_output_tokens=max_output_tokens,
    )
    usable_input_budget = max(64, input_budget - output_budget)

    system_tokens = estimate_message_tokens("system", RIOT_SYSTEM_PROMPT)

    # Reserve space for system prompt first, then summary + current message
    after_system_budget = max(32, usable_input_budget - system_tokens)
    summary_cap = min(settings.MAX_SUMMARY_TOKENS, max(32, after_system_budget // 3))
    prepared_summary, summary_compressed = prepare_summary_for_context(
        summary,
        max_summary_tokens=summary_cap,
    )
    summary_tokens = (
        estimate_message_tokens("system", prepared_summary) + 28
        if prepared_summary
        else 0
    )

    budget_for_user_and_history = max(16, after_system_budget - summary_tokens)
    prepared_message, user_truncated, _, user_tokens = prepare_user_message(
        current_message,
        available_tokens=budget_for_user_and_history,
    )
    user_message_tokens = user_tokens + estimate_tokens("user") + MESSAGE_FRAMING_TOKENS

    remaining_budget = usable_input_budget - (
        system_tokens + summary_tokens + user_message_tokens
    )

    if remaining_budget <= 0 or not history:
        return ContextWindowPlan(
            selected_history=[],
            prepared_message=prepared_message,
            prepared_summary=prepared_summary,
            system_tokens=system_tokens,
            summary_tokens=summary_tokens,
            history_tokens=0,
            user_message_tokens=user_message_tokens,
            estimated_input_tokens=system_tokens + summary_tokens + user_message_tokens,
            remaining_budget=max(0, remaining_budget),
            dropped_messages_count=len(history),
            user_message_truncated=user_truncated,
            summary_compressed=summary_compressed,
        )

    selected_groups: list[list[dict[str, Any]]] = []
    history_tokens = 0
    pairs = group_message_pairs(history)

    for group in reversed(pairs):
        group_tokens = sum(
            estimate_message_tokens(item.get("role", "user"), item.get("content", ""))
            for item in group
        )

        # Compress large individual history messages before deciding to drop the pair
        if group_tokens > remaining_budget and any(
            estimate_tokens(item.get("content", "")) >= settings.COMPRESSION_TRIGGER_TOKENS
            for item in group
        ):
            compressed_group = [
                {**item, "content": compress_text(item.get("content", ""))}
                for item in group
            ]
            compressed_tokens = sum(
                estimate_message_tokens(item.get("role", "user"), item.get("content", ""))
                for item in compressed_group
            )
            if compressed_tokens <= remaining_budget:
                group = compressed_group
                group_tokens = compressed_tokens

        if group_tokens > remaining_budget:
            break

        selected_groups.append(group)
        remaining_budget -= group_tokens
        history_tokens += group_tokens

    selected_history: list[dict[str, Any]] = []
    for group in reversed(selected_groups):
        selected_history.extend(group)

    dropped_count = len(history) - len(selected_history)
    estimated_input_tokens = (
        system_tokens + summary_tokens + history_tokens + user_message_tokens
    )

    return ContextWindowPlan(
        selected_history=selected_history,
        prepared_message=prepared_message,
        prepared_summary=prepared_summary,
        system_tokens=system_tokens,
        summary_tokens=summary_tokens,
        history_tokens=history_tokens,
        user_message_tokens=user_message_tokens,
        estimated_input_tokens=estimated_input_tokens,
        remaining_budget=remaining_budget,
        dropped_messages_count=dropped_count,
        user_message_truncated=user_truncated,
        summary_compressed=summary_compressed,
    )


def build_context_window(
    history: list[dict],
    current_message: str,
    summary: str | None = None,
    max_input_tokens: int | None = None,
    max_output_tokens: int | None = None,
) -> list[dict]:
    """
    Keep the newest complete user-assistant pairs that fit within the input budget.
    The system prompt, optional summary memory, and current user message are reserved first.
    """
    plan = build_context_plan(
        history=history,
        current_message=current_message,
        summary=summary,
        max_input_tokens=max_input_tokens,
        max_output_tokens=max_output_tokens,
    )
    return plan.selected_history


async def count_tokens_with_gemini(
    contents: str | list[dict[str, str]],
    model: str | None = None,
) -> dict[str, Any]:
    """
    Count exact tokens using Gemini's count_tokens API with graceful fallback to tiktoken.
    Distinguishes exact Gemini count from approximate tiktoken estimates.
    """
    target_model = model or settings.GEMINI_MODEL

    if isinstance(contents, str):
        fallback_tokens = estimate_tokens(contents)
        gemini_contents: Any = contents
    else:
        fallback_tokens = sum(
            estimate_message_tokens(item.get("role", "user"), item.get("content", ""))
            for item in contents
        )
        gemini_contents = [
            f"{item.get('role', 'user')}: {item.get('content', '')}"
            for item in contents
        ]

    try:
        client = _get_gemini_count_client()
        response = await client.aio.models.count_tokens(
            model=target_model,
            contents=gemini_contents,
        )
        if response.total_tokens is not None:
            return {
                "tokens": int(response.total_tokens),
                "source": "gemini_count_tokens",
                "is_exact": True,
                "model": target_model,
            }
    except Exception:
        logger.warning(
            "Gemini count_tokens failed for model %s; falling back to tiktoken estimate",
            target_model,
            exc_info=True,
        )

    return {
        "tokens": fallback_tokens,
        "source": "tiktoken_estimate",
        "is_exact": False,
        "model": target_model,
    }


def get_model_pricing(model: str | None) -> tuple[float, float, str]:
    """Resolve (input_per_million, output_per_million, matched_model_key) from settings."""
    pricing_map = settings.MODEL_PRICING_PER_MILLION
    if model:
        normalized = model.replace("models/", "").strip()
        if normalized in pricing_map:
            rates = pricing_map[normalized]
            return float(rates["input"]), float(rates["output"]), normalized

        # Match longest configured prefix (e.g., versioned model variants)
        for key in sorted(pricing_map.keys(), key=len, reverse=True):
            if normalized.startswith(key):
                rates = pricing_map[key]
                return float(rates["input"]), float(rates["output"]), key

    return (
        float(settings.DEFAULT_INPUT_COST_PER_MILLION),
        float(settings.DEFAULT_OUTPUT_COST_PER_MILLION),
        model or settings.GEMINI_MODEL,
    )


def calculate_cost_usd(
    model: str | None,
    input_tokens: int,
    output_tokens: int,
) -> float:
    """Calculate estimated API cost in USD from configurable per-million model pricing."""
    input_rate, output_rate, _ = get_model_pricing(model)
    cost = (
        (max(0, input_tokens) / 1_000_000) * input_rate
        + (max(0, output_tokens) / 1_000_000) * output_rate
    )
    return round(cost, 8)


def build_token_usage_metadata(
    model: str,
    estimated_input_tokens: int,
    estimated_output_tokens: int,
    actual_usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Combine actual Gemini usage_metadata (when available) with approximate tiktoken
    estimates, clearly flagging exact vs approximate counts and computing USD cost.
    """
    actual_in = None
    actual_out = None
    cache_read = 0

    if actual_usage:
        if actual_usage.get("input_tokens") is not None and actual_usage.get("input_tokens", 0) > 0:
            actual_in = int(actual_usage["input_tokens"])
        if actual_usage.get("output_tokens") is not None and actual_usage.get("output_tokens", 0) > 0:
            actual_out = int(actual_usage["output_tokens"])
        cache_read = int(actual_usage.get("cache_read_tokens") or 0)

    if actual_in is not None and actual_out is not None:
        usage_source = "gemini_actual"
        is_exact = True
    elif actual_in is not None or actual_out is not None:
        usage_source = "mixed"
        is_exact = False
    else:
        usage_source = "tiktoken_estimate"
        is_exact = False

    effective_input = actual_in if actual_in is not None else estimated_input_tokens
    effective_output = actual_out if actual_out is not None else estimated_output_tokens
    total_tokens = effective_input + effective_output
    cost_usd = calculate_cost_usd(model, effective_input, effective_output)

    return {
        "input_tokens": effective_input,
        "output_tokens": effective_output,
        "total_tokens": total_tokens,
        "actual_input_tokens": actual_in,
        "actual_output_tokens": actual_out,
        "estimated_input_tokens": estimated_input_tokens,
        "estimated_output_tokens": estimated_output_tokens,
        "cache_read_tokens": cache_read,
        "usage_source": usage_source,
        "is_exact": is_exact,
        "estimated_cost_usd": cost_usd,
    }
