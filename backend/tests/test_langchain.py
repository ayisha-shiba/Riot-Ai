
import asyncio

from app.services.langchain_service import generate_langchain_response_stream


async def main():
    message = "Explain what an LLM is in two sentences."

    print("RIOT: ", end="", flush=True)

    async for chunk in generate_langchain_response_stream(message):
        print(chunk, end="", flush=True)

    print()


if __name__ == "__main__":
    asyncio.run(main())
