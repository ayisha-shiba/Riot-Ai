
import asyncio

from app.services.langchain_service import (
    generate_langchain_response_stream,
)


async def main():
    history = [
        {
            "role": "user",
            "content": "My name is Shiba."
        },
        {
            "role": "assistant",
            "content": "Hello Shiba!"
        },
    ]

    message = "What is my name?"

    print("RIOT: ", end="", flush=True)

    async for chunk in generate_langchain_response_stream(
        message,
        history,
    ):
        print(chunk, end="", flush=True)

    print()


if __name__ == "__main__":
    asyncio.run(main())
