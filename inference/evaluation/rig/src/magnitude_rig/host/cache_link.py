"""Serve one build's SSH cache channel on the Linux rig's loopback interface.

OpenSSH forwards only a private Unix socket. A TCP reverse forward can be
exposed on all interfaces by sshd's GatewayPorts policy. Linux SO_REUSEPORT
lets overlapping runs each own a channel while sccache keeps one endpoint.
"""

import asyncio
import contextlib
import sys
from pathlib import Path

from .cache import PORT

MODULE = "magnitude_rig.host.cache_link"
READY = "mrig-cache-ready"


def socket_path(token: str) -> Path:
    if len(token) != 32 or any(c not in "0123456789abcdef" for c in token):
        raise ValueError("invalid cache channel name")
    return Path(f"/tmp/mrig-cache-{token}.sock")


async def _health(path: Path) -> bool:
    reader, writer = await asyncio.open_unix_connection(path)
    try:
        writer.write(b"GET /health HTTP/1.0\r\nHost: localhost\r\n\r\n")
        await writer.drain()
        return (await reader.readline()).split()[1:2] == [b"200"]
    finally:
        writer.close()


async def _copy(reader, writer):
    while data := await reader.read(128 * 1024):
        writer.write(data)
        await writer.drain()
    writer.write_eof()


async def _relay(path, reader, writer):
    with contextlib.closing(writer), contextlib.suppress(OSError):
        upstream, channel = await asyncio.open_unix_connection(path)
        with contextlib.closing(channel):
            await asyncio.gather(_copy(reader, channel), _copy(upstream, writer))


async def serve(path: Path):
    if not await asyncio.wait_for(_health(path), timeout=3):
        return
    control = asyncio.StreamReader()
    transport, _ = await asyncio.get_running_loop().connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(control), sys.stdin.buffer
    )
    with contextlib.closing(transport):
        async with await asyncio.start_server(
            lambda reader, writer: _relay(path, reader, writer),
            "127.0.0.1", PORT, reuse_port=True,
        ):
            print(READY, flush=True)
            await control.read(1)  # EOF when the controller exits, disconnects or moves


if __name__ == "__main__":
    socket = socket_path(sys.argv[1])
    try:
        asyncio.run(serve(socket))
    finally:
        socket.unlink(missing_ok=True)
