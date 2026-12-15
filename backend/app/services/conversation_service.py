
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.conversation import Conversation
from app.models.message import Message


async def create_conversation(
    db: AsyncSession,
) -> Conversation:
    conversation = Conversation()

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
) -> Message:
    message = Message(
        conversation_id=conversation_id,
        role=role,
        content=content,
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
        .order_by(Message.created_at)
    )

    return list(result.scalars().all())




async def get_all_conversations(
    db: AsyncSession,
) -> list[Conversation]:
    result = await db.execute(
        select(Conversation).order_by(
            Conversation.updated_at.desc()
        )
    )
    return list(result.scalars().all())


async def create_conversation(
    db: AsyncSession,
    title: str | None = None,
) -> Conversation:
    conversation = Conversation(title=title)

    db.add(conversation)
    await db.commit()
    await db.refresh(conversation)

    return conversation