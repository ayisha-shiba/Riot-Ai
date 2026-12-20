import asyncio

from app.core.database import AsyncSessionLocal
from app.services.conversation_service import save_message
import pytest

@pytest.mark.asyncio

async def test_message():
    async with AsyncSessionLocal() as db:
        try:
            message = await save_message(
                db=db,
                conversation_id=1,
                role="user",
                content="Explain Python in simple terms",
            )

            print("Message saved successfully!")
            print("Message ID:", message.id)
            print("Conversation ID:", message.conversation_id)
            print("Content:", message.content)

        except Exception as error:
            await db.rollback()
            print("Message saving failed:", repr(error))


asyncio.run(test_message())