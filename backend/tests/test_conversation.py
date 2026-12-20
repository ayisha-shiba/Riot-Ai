import asyncio
import pytest

from app.core.database import AsyncSessionLocal
from app.services.conversation_service import create_conversation


async def test_conversation():
    async with AsyncSessionLocal() as db:
        try:
            conversation = await create_conversation(db)

            print("Conversation created!")
            print("Conversation ID:", conversation.id)

        except Exception as error:
            await db.rollback()
            print("Conversation creation failed:", repr(error))


asyncio.run(test_conversation())