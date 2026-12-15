"""Private sccache WebDAV object store. Only trusted builders may supply compiler output."""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import shutil
import stat
import tempfile
import threading
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BIND = "100.70.42.106"
PORT = 7789
ENDPOINT = f"http://{BIND}:{PORT}"
LOOPBACK_ENDPOINT = f"http://127.0.0.1:{PORT}"
MAX_BYTES = 32 << 30
RESERVE_BYTES = 16 << 30

# sccache probes the backend at startup, then shards objects by their first three digits.
OBJECT = re.compile(
    r"/(?:([a-f0-9])/([a-f0-9])/([a-f0-9])/(\1\2\3[a-f0-9]{29,125})|\.sccache_check)"
)
COLLECTION = re.compile(r"/(?:[a-f0-9]/){0,3}")
FILENAME = re.compile(r"[a-f0-9]{32,128}|\.sccache_check")


def charge(size):
    # Include a minimum allocation to bound the number of tiny objects in the index.
    return max(64 << 10, (size + 4095) // 4096 * 4096)


@dataclass
class Entry:
    amount: int
    readers: int = 0


class Cache:
    """One process owns the directory. Network transfers never hold the index lock."""

    def __init__(self, directory, max_bytes, reserve_bytes):
        self.directory = directory
        self.max_bytes = max_bytes
        self.reserve_bytes = reserve_bytes
        self.lock = threading.Lock()
        self.entries = OrderedDict()
        self.used = self.pending = self.unwritten = 0
        self.block_size = os.statvfs(directory).f_frsize
        self.hits = self.misses = self.puts = self.evictions = 0
        objects = []
        for path in directory.iterdir():
            info = path.lstat()
            if stat.S_ISREG(info.st_mode):
                if path.name.startswith(".incoming-"):
                    path.unlink()
                elif FILENAME.fullmatch(path.name):
                    objects.append((info.st_mtime_ns, path, info.st_size))
        for _, path, size in sorted(objects):
            self.entries[path] = Entry(charge(size))
            self.used += charge(size)
        self._make_room(0)

    def _allocation(self, size):
        return (size + self.block_size - 1) // self.block_size * self.block_size

    def _make_room(self, amount, allocation=0, replacing=None):
        # Quota covers entire in-flight objects. Free space already excludes blocks written.
        required = self.pending + amount
        headroom = self.reserve_bytes + self.unwritten + allocation
        free = shutil.disk_usage(self.directory).free
        # Count staging space as well as published objects. Keep the previous version
        # readable until a successful rename, even when a client disconnects mid-upload.
        if required > self.max_bytes:
            return False
        while self.used + required > self.max_bytes or free < headroom:
            needed = max(self.used + required - self.max_bytes, headroom - free)
            victims = []
            for path, entry in self.entries.items():
                if path != replacing and not entry.readers:
                    victims.append(path)
                    needed -= entry.amount
                    if needed <= 0:
                        break
            if not victims or (needed > 0 and amount):
                return False
            for path in victims:
                path.unlink()
                self.used -= self.entries.pop(path).amount
                self.evictions += 1
            # Actual disk blocks reclaimed may differ from the index charge.
            free = shutil.disk_usage(self.directory).free
        return True

    def health(self):
        with self.lock:
            return dict(
                entries=len(self.entries),
                bytes=self.used,
                max_bytes=self.max_bytes,
                hits=self.hits,
                misses=self.misses,
                puts=self.puts,
                evictions=self.evictions,
            )

    @contextmanager
    def get(self, path):
        with self.lock:
            entry = self.entries.get(path)
            if entry is None:
                self.misses += 1
            else:
                file = os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb")
                self.entries.move_to_end(path)
                entry.readers += 1
                self.hits += 1
        if entry is None:
            yield None
            return
        try:
            with file:
                os.utime(file.fileno())
                yield file
        finally:
            with self.lock:
                entry.readers -= 1
                # Replaced files still consume space until the last open reader closes.
                if not entry.readers and self.entries.get(path) is not entry:
                    self.used -= entry.amount

    def put(self, path, size, stream):
        amount = charge(size)
        allocation = outstanding = self._allocation(size)
        with self.lock:
            if not self._make_room(amount, allocation, replacing=path):
                return False
            self.pending += amount
            self.unwritten += outstanding
        temporary = None
        published = False
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.directory, prefix=".incoming-", delete=False, buffering=0
            ) as file:
                temporary = Path(file.name)
                written = 0
                while written < size:
                    data = stream.read(min(size - written, 256 << 10))
                    if not data:
                        raise ConnectionError("incomplete upload")
                    # Update the reservation atomically with the bounded, unbuffered write
                    # so a concurrent free-space sample cannot count those blocks twice.
                    with self.lock:
                        if file.write(data) != len(data):
                            raise OSError("short cache write")
                        written += len(data)
                        remaining = allocation - self._allocation(written)
                        self.unwritten -= outstanding - remaining
                        outstanding = remaining
            with self.lock:
                if shutil.disk_usage(self.directory).free < self.reserve_bytes:
                    return False
                temporary.replace(path)
                old = self.entries.pop(path, None)
                if old and not old.readers:
                    self.used -= old.amount
                self.entries[path] = Entry(amount)
                self.used += amount
                self.pending -= amount
                published = True
                self.puts += 1
                return True
        finally:
            if not published:
                try:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
                finally:
                    with self.lock:
                        self.pending -= amount
                        self.unwritten -= outstanding


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def log_request(self, *args):
        pass

    def reply(self, status, body=b"", content_type="application/octet-stream", size=None):
        self.send_response(status)
        self.send_header("Content-Length", str(len(body) if size is None else size))
        self.send_header("Content-Type", content_type)
        self.end_headers()
        if body and self.command != "HEAD":
            self.wfile.write(body)

    def object_path(self):
        match = OBJECT.fullmatch(self.path)
        if match:
            return self.server.cache.directory / (match[4] or ".sccache_check")
        return None

    def do_GET(self):
        if self.path == "/health":
            return self.reply(
                200, json.dumps(self.server.cache.health()).encode(), "application/json"
            )
        path = self.object_path()
        if path is None:
            return self.reply(404)
        with self.server.cache.get(path) as file:
            if file is None:
                return self.reply(404)
            self.reply(200, size=os.fstat(file.fileno()).st_size)
            if self.command != "HEAD":
                self.connection.sendfile(file)

    do_HEAD = do_GET

    def do_PUT(self):
        path = self.object_path()
        if path is None:
            return self.reply(404)
        lengths = self.headers.get_all("Content-Length", [])
        if (
            "Transfer-Encoding" in self.headers
            or len(lengths) != 1
            or not re.fullmatch(r"[0-9]{1,12}", lengths[0])
        ):
            return self.reply(411)
        size = int(lengths[0])
        if not 0 < size <= min(self.server.cache.max_bytes, 1 << 30):
            return self.reply(413)
        try:
            stored = self.server.cache.put(path, size, self.rfile)
        except ConnectionError:
            return self.reply(400)
        return self.reply(201 if stored else 507)

    # OpenDAL checks parent collections before writing. Shards are virtual.
    def do_MKCOL(self):
        self.reply(201 if COLLECTION.fullmatch(self.path) else 404)

    def do_PROPFIND(self):
        if not COLLECTION.fullmatch(self.path):
            return self.reply(404)
        self.reply(
            207,
            (
                f'<D:multistatus xmlns:D="DAV:"><D:response><D:href>{self.path}</D:href>'
                "<D:propstat><D:prop><D:resourcetype><D:collection/></D:resourcetype>"
                f"<D:getlastmodified>{self.date_time_string()}</D:getlastmodified>"
                "<D:getcontentlength>0</D:getcontentlength></D:prop>"
                "<D:status>HTTP/1.1 200 OK</D:status></D:propstat></D:response></D:multistatus>"
            ).encode(),
            "application/xml",
        )


class Server(ThreadingHTTPServer):
    daemon_threads = False  # Hold the directory lock until all active requests finish.
    request_queue_size = 128

    def verify_request(self, request, address):
        return address[0] in self.allowed

    def process_request(self, request, address):
        self.slots.acquire()
        try:
            super().process_request(request, address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()


@contextmanager
def server(address, allowed, directory, max_bytes=MAX_BYTES, reserve_bytes=RESERVE_BYTES):
    import fcntl

    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.is_symlink() or directory.stat().st_mode & 0o077:
        raise ValueError("cache directory must be private (0700)")
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with Server(address, Handler) as http:
            http.allowed = frozenset(allowed)
            http.slots = threading.BoundedSemaphore(64)
            http.cache = Cache(directory, max_bytes, reserve_bytes)
            yield http
    finally:
        os.close(fd)


def private_ip(value):
    ip = ipaddress.IPv4Address(value)
    if ip not in ipaddress.ip_network("100.64.0.0/10") and not ip.is_loopback:
        raise argparse.ArgumentTypeError("expected a Tailscale or loopback address")
    return str(ip)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", type=private_ip, default=BIND)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--allow", type=private_ip, action="append", required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--max-bytes", type=int, default=MAX_BYTES)
    parser.add_argument("--reserve-bytes", type=int, default=RESERVE_BYTES)
    args = parser.parse_args()
    if args.max_bytes <= 0 or args.reserve_bytes < 0:
        parser.error("invalid storage limits")
    with server(
        (args.bind, args.port), args.allow, args.directory, args.max_bytes, args.reserve_bytes
    ) as http:
        http.serve_forever()


if __name__ == "__main__":
    main()
