"""Private WebDAV cache protocol and storage invariants."""

import argparse
import io
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest

from magnitude_rig.host import cache

LOCAL = "127.0.0.1"
BLOCK = cache.charge(1)
KEY = "abc" + "0" * 61
URL = f"/a/b/c/{KEY}"


@contextmanager
def running(directory, allowed=(LOCAL,)):
    with cache.server((LOCAL, 0), allowed, directory, 3 * BLOCK, 0) as http:
        thread = threading.Thread(target=http.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield http
        finally:
            http.shutdown()
            thread.join()


def request(http, method, path, body=None, headers=None):
    client = HTTPConnection(*http.server_address, timeout=3)
    try:
        client.request(method, path, body, headers or {})
        response = client.getresponse()
        return response.status, response.read()
    finally:
        client.close()


def test_webdav_sccache(tmp_path):
    with running(tmp_path) as http:
        assert request(http, "GET", "/.sccache_check")[0] == 404
        for path in ("/", "/a/b/c/"):
            status, body = request(http, "PROPFIND", path, b"<propfind/>")
            assert status == 207
            xml = ElementTree.fromstring(body)
            assert xml.findtext(".//{DAV:}href") == path
            assert xml.find(".//{DAV:}collection") is not None
            assert xml.findtext(".//{DAV:}getlastmodified")
        assert request(http, "PUT", "/.sccache_check", b"Hello, World!")[0] == 201
        assert request(http, "GET", URL)[0] == 404
        assert request(http, "PUT", URL, b"compiled")[0] == 201
        assert request(http, "HEAD", URL) == (200, b"")
        assert request(http, "GET", URL) == (200, b"compiled")
        assert (tmp_path / KEY).stat().st_mode & 0o777 == 0o600
        health = json.loads(request(http, "GET", "/health")[1])
        assert health["entries"] == health["puts"] == health["hits"] == health["misses"] == 2


def test_access_and_path_limits(tmp_path):
    for ip in ("0.0.0.0", "8.8.8.8", "192.168.1.1"):
        with pytest.raises(argparse.ArgumentTypeError):
            cache.private_ip(ip)
    assert cache.private_ip(cache.BIND) == cache.BIND
    with running(tmp_path, (cache.BIND,)) as http:
        with pytest.raises(ConnectionError):
            request(http, "GET", "/health")
    with running(tmp_path) as http:
        for path in (
            "/../outside",
            "/%2e%2e/outside",
            "/health",
            URL + "?x",
            URL.replace("/a/", "/f/"),
        ):
            assert request(http, "PUT", path, b"x")[0] == 404
        assert request(http, "PUT", URL, b"x", {"Content-Length": str(4 * BLOCK)})[0] == 413
        assert request(http, "PUT", URL, b"x", {"Transfer-Encoding": "chunked"})[0] == 411
        assert list(tmp_path.iterdir()) == []


def test_restart_recovers_lru_and_removes_staging_files(tmp_path):
    a, b, c = (tmp_path / (char * 64) for char in "abc")
    with cache.server((LOCAL, 0), [LOCAL], tmp_path, 2 * BLOCK, 0) as http:
        for path in (a, b):
            assert http.cache.put(path, 1, io.BytesIO(b"x"))
            os.utime(path, (1, 1))
        with http.cache.get(a) as file:
            assert file.read() == b"x"
        with pytest.raises(BlockingIOError), cache.server((LOCAL, 0), [LOCAL], tmp_path):
            pytest.fail("a second writer acquired the directory")
    (tmp_path / ".incoming-stale").touch()
    with cache.server((LOCAL, 0), [LOCAL], tmp_path, 2 * BLOCK, 0) as http:
        assert http.cache.put(c, 1, io.BytesIO(b"c"))
        assert set(tmp_path.iterdir()) == {a, c}
        assert http.cache.health()["evictions"] == 1


def test_replacement_does_not_expose_partial_data_or_overcommit(tmp_path):
    store = cache.Cache(tmp_path, 2 * BLOCK, 0)
    path = tmp_path / KEY
    assert store.put(path, 3, io.BytesIO(b"old"))
    with pytest.raises(ConnectionError):
        store.put(path, 3, io.BytesIO(b"n"))
    assert list(tmp_path.iterdir()) == [path]
    with store.get(path) as old:
        assert store.put(path, 3, io.BytesIO(b"new"))
        assert old.read() == b"old"
        assert path.read_bytes() == b"new"
        assert store.health()["bytes"] == 2 * BLOCK
        assert not store.put(path, 1, io.BytesIO(b"x"))
    assert store.health()["bytes"] == BLOCK
    assert store.pending == store.unwritten == 0


def test_reserve_and_simultaneous_uploads(tmp_path, monkeypatch):
    free = SimpleNamespace(free=BLOCK + os.statvfs(tmp_path).f_frsize)
    monkeypatch.setattr(cache.shutil, "disk_usage", lambda _: free)
    store = cache.Cache(tmp_path, 3 * BLOCK, BLOCK)
    path = tmp_path / KEY

    class ConcurrentRead(io.BytesIO):
        def read(self, size):
            assert not store.put(path, 1, io.BytesIO(b"x"))
            assert not path.exists()
            return super().read(size)

    assert store.put(path, 1, ConcurrentRead(b"y"))
    free.free = BLOCK
    assert not store.put(path, 1, io.BytesIO(b"x"))
    assert path.read_bytes() == b"y"


def test_staging_bytes_count_once_against_physical_free_space(tmp_path, monkeypatch):
    reserve = BLOCK

    def disk_usage(directory):
        written = sum(path.stat().st_size for path in directory.iterdir())
        return SimpleNamespace(free=reserve + 3 * BLOCK - written)

    monkeypatch.setattr(cache.shutil, "disk_usage", disk_usage)
    store = cache.Cache(tmp_path, 5 * BLOCK, reserve)
    first, second = tmp_path / KEY, tmp_path / ("d" * 64)
    staged, resume = threading.Event(), threading.Event()

    class PausedUpload(io.BytesIO):
        def read(self, size):
            if self.tell():
                staged.set()
                assert resume.wait(5)
            return super().read(min(size, BLOCK))

    with ThreadPoolExecutor(max_workers=1) as pool:
        upload = pool.submit(store.put, first, 2 * BLOCK, PausedUpload(b"x" * (2 * BLOCK)))
        try:
            assert staged.wait(5)
            assert store.pending == 2 * BLOCK
            assert store.unwritten == BLOCK
            assert not store.put(second, 2 * BLOCK, io.BytesIO(b"y" * (2 * BLOCK)))
            assert store.put(second, BLOCK, io.BytesIO(b"y" * BLOCK))
        finally:
            resume.set()
        assert upload.result()
    assert store.pending == store.unwritten == 0
    assert disk_usage(tmp_path).free == reserve
    assert store.health()["evictions"] == 0
