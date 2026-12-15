import asyncio
import httpx

URL = "http://127.0.0.1:8000/api/v1/chat/structured"

async def send_request(client, number):
    try:
        response = await client.post(
            URL,
            json={"message": "Explain Python"}
        )

        print(f"Request {number}: {response.status_code}")

    except httpx.RequestError as error:
        print(f"Request {number}: Connection error - {error}")


async def main():
    limits = httpx.Limits(
        max_connections=20,
        max_keepalive_connections=20
    )

    async with httpx.AsyncClient(limits=limits, timeout=60) as client:
        await asyncio.gather(*[
            send_request(client, i)
            for i in range(1, 12)
        ])


asyncio.run(main())