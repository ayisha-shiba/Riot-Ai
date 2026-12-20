from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.models.conversation import Conversation
from app.models.message import Message
from app.services.token_service import calculate_cost_usd


async def create_conversation(
    db: AsyncSession,
    title: str | None = None,
) -> Conversation:
    conversation = Conversation(title=title)

    db.add(conversation)
    await db.commit()
    await db.refresh(conversation)

    return conversation


async def get_conversation(
    db: AsyncSession,
    conversation_id: int,
) -> Conversation | None:
    result = await db.execute(
        select(Conversation).where(
            Conversation.id == conversation_id
        )
    )

    return result.scalar_one_or_none()


async def save_message(
    db: AsyncSession,
    conversation_id: int,
    role: str,
    content: str,
    metadata: dict[str, Any] | None = None,
) -> Message:
    message = Message(
        conversation_id=conversation_id,
        role=role,
        content=content,
        metadata_=metadata,
    )

    db.add(message)
    await db.commit()
    await db.refresh(message)

    return message


async def get_conversation_messages(
    db: AsyncSession,
    conversation_id: int,
) -> list[Message]:
    result = await db.execute(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at, Message.id)
    )

    return list(result.scalars().all())


async def get_unsummarized_messages(
    db: AsyncSession,
    conversation_id: int,
    summary_last_message_id: int | None = None,
) -> list[Message]:
    query = select(Message).where(Message.conversation_id == conversation_id)

    if summary_last_message_id is not None:
        query = query.where(Message.id > summary_last_message_id)

    result = await db.execute(query.order_by(Message.id.asc()))
    return list(result.scalars().all())


async def update_conversation_summary(
    db: AsyncSession,
    conversation_id: int,
    summary: str,
    last_message_id: int,
) -> Conversation | None:
    conversation = await get_conversation(db, conversation_id)
    if conversation is None:
        return None

    if (
        conversation.summary_last_message_id is not None
        and last_message_id <= conversation.summary_last_message_id
    ):
        return conversation

    conversation.summary = summary
    conversation.summary_last_message_id = last_message_id

    await db.commit()
    await db.refresh(conversation)

    return conversation


async def get_all_conversations(
    db: AsyncSession,
) -> list[Conversation]:
    result = await db.execute(
        select(Conversation).order_by(
            Conversation.updated_at.desc()
        )
    )

    return list(result.scalars().all())


def summarize_conversation_token_usage(
    conversation_id: int,
    metadata_items: list[dict[str, Any] | None],
    total_message_count: int | None = None,
) -> dict[str, Any]:
    """Aggregate actual vs estimated token usage and cost from message metadata."""
    total_input = 0
    total_output = 0
    actual_input = 0
    actual_output = 0
    estimated_input = 0
    estimated_output = 0
    exact_turns = 0
    estimated_turns = 0
    total_cost_usd = 0.0
    latest_model: str | None = None
    latest_usage_source: str | None = None

    for meta in metadata_items:
        if not meta:
            continue

        msg_model = meta.get("model")
        if msg_model:
            latest_model = msg_model

        in_tok = meta.get("input_tokens")
        out_tok = meta.get("output_tokens")
        est_in = meta.get("estimated_input_tokens")
        est_out = meta.get("estimated_output_tokens")
        act_in = meta.get("actual_input_tokens")
        act_out = meta.get("actual_output_tokens")
        is_exact = bool(meta.get("is_exact"))
        usage_source = meta.get("usage_source")

        # Backward compatibility with Batch 1 metadata that only stored estimated_output_tokens
        effective_in = int(in_tok if in_tok is not None else (est_in or 0))
        effective_out = int(out_tok if out_tok is not None else (est_out or 0))

        total_input += effective_in
        total_output += effective_out
        estimated_input += int(est_in if est_in is not None else effective_in)
        estimated_output += int(est_out if est_out is not None else effective_out)

        if act_in is not None:
            actual_input += int(act_in)
        if act_out is not None:
            actual_output += int(act_out)

        if is_exact:
            exact_turns += 1
        elif effective_in > 0 or effective_out > 0:
            estimated_turns += 1

        if usage_source:
            latest_usage_source = usage_source
        elif effective_out > 0:
            latest_usage_source = "tiktoken_estimate"

        msg_cost = meta.get("estimated_cost_usd")
        if msg_cost is not None:
            total_cost_usd += float(msg_cost)
        elif effective_in > 0 or effective_out > 0:
            total_cost_usd += calculate_cost_usd(
                msg_model, effective_in, effective_out
            )

    return {
        "conversation_id": conversation_id,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "total_tokens": total_input + total_output,
        "actual_input_tokens": actual_input,
        "actual_output_tokens": actual_output,
        "estimated_input_tokens": estimated_input,
        "estimated_output_tokens": estimated_output,
        "exact_turns": exact_turns,
        "estimated_turns": estimated_turns,
        "message_count": (
            total_message_count
            if total_message_count is not None
            else len(metadata_items)
        ),
        "total_cost_usd": round(total_cost_usd, 8),
        "latest_model": latest_model,
        "latest_usage_source": latest_usage_source,
        "context_budget": {
            "max_input_tokens": settings.MAX_INPUT_TOKENS,
            "max_output_tokens": settings.MAX_OUTPUT_TOKENS,
            "max_user_message_tokens": settings.MAX_USER_MESSAGE_TOKENS,
        },
    }


async def get_conversation_token_usage(
    db: AsyncSession,
    conversation_id: int,
) -> dict[str, Any]:
    """Fetch only metadata rows for a conversation and compute usage totals."""
    result = await db.execute(
        select(Message.role, Message.metadata_)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.id.asc())
    )
    rows = result.all()
    assistant_metadata = [
        meta for role, meta in rows if role == "assistant" and meta is not None
    ]
    return summarize_conversation_token_usage(
        conversation_id=conversation_id,
        metadata_items=assistant_metadata,
        total_message_count=len(rows),
    )
