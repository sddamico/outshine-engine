"""Expose the host's local Messages socket on loopback inside an offline task container."""

import asyncio


async def relay(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    finally:
        writer.close()


async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    source, sink = await asyncio.open_unix_connection("/run/glimmer-api")
    await asyncio.gather(relay(reader, sink), relay(source, writer), return_exceptions=True)


async def main() -> None:
    async with await asyncio.start_server(handle, "127.0.0.1", 8001) as server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
