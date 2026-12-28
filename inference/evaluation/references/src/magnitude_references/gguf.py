"""GGUF access for the independent model references.

Typed headers read from a local file or from immutable Hugging Face revisions by HTTP byte range,
tensor bytes from either, exact dequantization to float32, and a streaming writer that keeps every
metadata value's GGUF type. Dequantization uses the NumPy decoders of gguf-py at llama.cpp v0.9.0
(`cd959bae99ff`, pinned by the workspace, the converter's revision); the quantized formats are
defined by ggml, so this is the format's own decoder and is independent of the engine under test.
MXFP4 decodes through tables built from that decoder's own definitions (`dequantize_mxfp4`), equal to it
bit for bit (tests/test_gguf.py).
"""
from __future__ import annotations

import base64
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
import hashlib
import json
from pathlib import Path
import re
import struct
import time
import urllib.error
import urllib.request
import zlib

import numba
import numpy as np
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFValueType
from gguf.quants import MXFP4, dequantize as ggml_dequantize


class ElasticType(IntEnum):
    """Magnitude-native Elastic (Matryoshka SignSwap trellis) GGML tensor type IDs (`10100 + bits`).

    `EQ5..EQ8` use the canonical Unified Strictly-Nested Dual-Bank wire layout (`169 / 202 / 235 / 268 B`).
    `EQ6_LEGACY` (`197 B`) and `EQ8_LEGACY` (`263 B`) are read-only compatibility variants sharing wire IDs
    `10106` / `10108`, auto-detected from GGUF tensor spans by `parse_header`.
    """
    EQ1 = 10101
    EQ2 = 10102
    EQ3 = 10103
    EQ4 = 10104
    EQ5 = 10105
    EQ6 = 10106
    EQ7 = 10107
    EQ8 = 10108
    EQ6_LEGACY = -10106
    EQ8_LEGACY = -10108
    # Legacy aliases accepted by `tensor_type_from_name` / existing callers; canonical `.name` is `EQ*`.
    ELASTIC_1 = 10101
    ELASTIC_2 = 10102
    ELASTIC_3 = 10103
    ELASTIC_4 = 10104
    ELASTIC_5 = 10105
    ELASTIC_6 = 10106
    ELASTIC_7 = 10107
    ELASTIC_8 = 10108
    ELASTIC_6_LEGACY = -10106
    ELASTIC_8_LEGACY = -10108


TensorType = GGMLQuantizationType | ElasticType

# (planes, refinement_kind, block_elements, block_bytes) for Magnitude Elastic formats.
# `refinement_kind`: 0 = single-bank (`EQ1..EQ4`), 4 = legacy 4-bit odd residual (`EQ6_LEGACY`/`EQ8_LEGACY`),
# 5..8 = Dual-Bank (`EQ5..EQ8`, Bank-1 plane count `q = refinement_kind - 4`).
ELASTIC_SPECS: dict[ElasticType, tuple[int, int, int, int]] = {
    ElasticType.EQ1: (1, 0, 256, 35),
    ElasticType.EQ2: (2, 0, 256, 68),
    ElasticType.EQ3: (3, 0, 256, 101),
    ElasticType.EQ4: (4, 0, 256, 134),
    ElasticType.EQ5: (4, 5, 256, 169),
    ElasticType.EQ6: (4, 6, 256, 202),
    ElasticType.EQ7: (4, 7, 256, 235),
    ElasticType.EQ8: (4, 8, 256, 268),
    ElasticType.EQ6_LEGACY: (2, 4, 256, 197),
    ElasticType.EQ8_LEGACY: (4, 4, 256, 263),
}

_ELASTIC_LEGACY_COMPAT: dict[ElasticType, ElasticType] = {
    ElasticType.EQ6: ElasticType.EQ6_LEGACY,
    ElasticType.EQ8: ElasticType.EQ8_LEGACY,
}


def wire_type_id(kind: TensorType) -> int:
    """GGML wire type ID written to GGUF headers (legacy EQ6/EQ8 share 10106/10108)."""
    if kind is ElasticType.EQ6_LEGACY:
        return int(ElasticType.EQ6)
    if kind is ElasticType.EQ8_LEGACY:
        return int(ElasticType.EQ8)
    return int(kind)


def is_elastic(kind: TensorType) -> bool:
    return isinstance(kind, ElasticType)


def parse_tensor_type(raw_id: int) -> TensorType:
    if raw_id > 0 and raw_id in ElasticType._value2member_map_:
        return ElasticType(raw_id)
    return GGMLQuantizationType(raw_id)


def tensor_type_from_name(name: str) -> TensorType:
    if name in ElasticType.__members__:
        return ElasticType[name]
    return GGMLQuantizationType[name]


def quant_size(kind: TensorType) -> tuple[int, int]:
    if isinstance(kind, ElasticType):
        _, _, block, size = ELASTIC_SPECS[kind]
        return block, size
    return GGML_QUANT_SIZES[kind]

RETRIES = 6  # transient network failures on long range reads (backoff 1, 2, 4, 8, 16 s)
ALIGNMENT_KEY = "general.alignment"
DEFAULT_ALIGNMENT = 32
SCALARS = {
    GGUFValueType.UINT8: "B", GGUFValueType.INT8: "b", GGUFValueType.UINT16: "H", GGUFValueType.INT16: "h",
    GGUFValueType.UINT32: "I", GGUFValueType.INT32: "i", GGUFValueType.FLOAT32: "f", GGUFValueType.BOOL: "?",
    GGUFValueType.UINT64: "Q", GGUFValueType.INT64: "q", GGUFValueType.FLOAT64: "d",
}


class HeaderIncomplete(Exception):
    """The bytes read so far end inside the header."""


@dataclass(frozen=True)
class Value:
    """One metadata value with its GGUF type (and the element type of an array)."""
    kind: GGUFValueType
    value: object
    item: GGUFValueType | None = None

    def to_json(self) -> dict:
        return {"kind": self.kind.name, "item": self.item.name if self.item is not None else None, "value": self.value}

    @staticmethod
    def from_json(record: dict) -> "Value":
        item = GGUFValueType[record["item"]] if record["item"] is not None else None
        return Value(GGUFValueType[record["kind"]], record["value"], item)


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]  # GGUF order: ne[0] (innermost, row length) first
    type: TensorType
    offset: int  # relative to the file's data section

    @property
    def nbytes(self) -> int:
        block, size = quant_size(self.type)
        if self.shape[0] % block:
            raise ValueError(f"{self.name}: row length {self.shape[0]} is not a multiple of {self.type.name} blocks")
        return int(np.prod(self.shape[1:], dtype=np.int64)) * self.shape[0] // block * size

    @property
    def array_shape(self) -> tuple[int, ...]:
        """NumPy (row-major) shape: the GGUF shape reversed."""
        return tuple(reversed(self.shape))


@dataclass(frozen=True)
class Header:
    metadata: dict[str, Value]
    tensors: dict[str, TensorInfo]
    data_offset: int

    def get(self, key: str):
        return self.metadata[key].value

    def to_json(self) -> dict:
        return {"metadata": {key: value.to_json() for key, value in self.metadata.items()},
                "tensors": [{"name": t.name, "shape": list(t.shape), "type": t.type.name, "offset": t.offset}
                            for t in self.tensors.values()],
                "data_offset": self.data_offset}

    @staticmethod
    def from_json(record: dict) -> "Header":
        tensors = {t["name"]: TensorInfo(t["name"], tuple(t["shape"]), tensor_type_from_name(t["type"]), t["offset"])
                   for t in record["tensors"]}
        metadata = {key: Value.from_json(value) for key, value in record["metadata"].items()}
        return Header(metadata, tensors, record["data_offset"])


class _Cursor:
    def __init__(self, data: bytes):
        self.data, self.offset = data, 0

    def take(self, size: int) -> bytes:
        if self.offset + size > len(self.data):
            raise HeaderIncomplete
        chunk = self.data[self.offset:self.offset + size]
        self.offset += size
        return chunk

    def unpack(self, fmt: str):
        return struct.unpack("<" + fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        return self.take(self.unpack("Q")).decode("utf-8")

    def value(self, kind: GGUFValueType) -> Value:
        if kind in SCALARS:
            return Value(kind, self.unpack(SCALARS[kind]))
        if kind == GGUFValueType.STRING:
            return Value(kind, self.string())
        if kind == GGUFValueType.ARRAY:
            item = GGUFValueType(self.unpack("I"))
            count = self.unpack("Q")
            if item in SCALARS:
                fmt = SCALARS[item]
                values = list(struct.unpack(f"<{count}{fmt}", self.take(count * struct.calcsize(fmt))))
            else:
                values = [self.value(item).value for _ in range(count)]
            return Value(kind, values, item)
        raise ValueError(f"unsupported GGUF value type {kind}")


def _align_up(value: int, alignment: int) -> int:
    return -(-value // alignment) * alignment


def _disambiguate_legacy_elastic(tensors: dict[str, TensorInfo], data_offset: int, alignment: int,
                                 file_size: int | None) -> dict[str, TensorInfo]:
    """Disambiguate legacy 197 B `EQ6` / 263 B `EQ8` from Dual-Bank 202 B / 268 B sharing GGML IDs 10106/10108."""
    if not any(info.type in _ELASTIC_LEGACY_COMPAT for info in tensors.values()):
        return tensors
    sorted_offsets = sorted({info.offset for info in tensors.values()})
    next_offset: dict[int, int] = {
        sorted_offsets[i]: sorted_offsets[i + 1] for i in range(len(sorted_offsets) - 1)
    }

    votes: dict[str, str] = {}
    saw_legacy = False
    saw_dual = False
    for name, info in tensors.items():
        legacy = _ELASTIC_LEGACY_COMPAT.get(info.type)
        if legacy is None or not info.shape or info.shape[0] % 256 != 0:
            continue
        n_blocks = int(np.prod(info.shape, dtype=np.int64)) // 256
        nbytes_dual = n_blocks * ELASTIC_SPECS[info.type][3]
        nbytes_leg = n_blocks * ELASTIC_SPECS[legacy][3]
        aligned_dual = _align_up(nbytes_dual, alignment)
        aligned_leg = _align_up(nbytes_leg, alignment)
        nxt = next_offset.get(info.offset)
        vote = "ambiguous"
        if nxt is not None:
            span = nxt - info.offset
            if span == aligned_leg and span != aligned_dual:
                vote = "legacy"
            elif span == aligned_dual and span != aligned_leg:
                vote = "dual"
        elif file_size is not None and file_size >= data_offset + info.offset:
            tail = file_size - data_offset - info.offset
            matches_leg = tail in (nbytes_leg, aligned_leg)
            matches_dual = tail in (nbytes_dual, aligned_dual)
            if matches_leg and not matches_dual:
                vote = "legacy"
            elif matches_dual and not matches_leg:
                vote = "dual"
        votes[name] = vote
        if vote == "legacy":
            saw_legacy = True
        elif vote == "dual":
            saw_dual = True

    if saw_legacy and saw_dual:
        raise ValueError("conflicting legacy and dual-bank Elastic tensor layouts in GGUF")
    if not saw_legacy:
        return tensors
    out = dict(tensors)
    for name in votes:
        info = out[name]
        out[name] = TensorInfo(info.name, info.shape, _ELASTIC_LEGACY_COMPAT[info.type], info.offset)
    return out


def parse_header(data: bytes, *, file_size: int | None = None) -> Header:
    """Parse a complete header from the leading bytes of a GGUF file (HeaderIncomplete if too short)."""
    cursor = _Cursor(data)
    if cursor.take(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version = cursor.unpack("I")
    if version != 3:
        raise ValueError(f"unsupported GGUF version {version}")
    tensor_count, metadata_count = cursor.unpack("Q"), cursor.unpack("Q")
    metadata = {}
    for _ in range(metadata_count):
        key = cursor.string()
        metadata[key] = cursor.value(GGUFValueType(cursor.unpack("I")))
    tensors = {}
    for _ in range(tensor_count):
        name = cursor.string()
        dims = cursor.unpack("I")
        shape = tuple(cursor.unpack("Q") for _ in range(dims))
        tensors[name] = TensorInfo(name, shape, parse_tensor_type(cursor.unpack("I")), cursor.unpack("Q"))
    alignment = metadata[ALIGNMENT_KEY].value if ALIGNMENT_KEY in metadata else DEFAULT_ALIGNMENT
    data_offset = _align_up(cursor.offset, alignment)
    tensors = _disambiguate_legacy_elastic(tensors, data_offset, alignment, file_size)
    return Header(metadata, tensors, data_offset)


class Source:
    """One GGUF file: its header and byte-range access to its tensor data."""

    header: Header

    def read(self, offset: int, size: int) -> bytes:
        raise NotImplementedError

    def tensor_bytes(self, name: str) -> np.ndarray:
        info = self.header.tensors[name]
        return np.frombuffer(self.read(self.header.data_offset + info.offset, info.nbytes), dtype=np.uint8)


class LocalSource(Source):
    def __init__(self, path: Path):
        self.path = Path(path)
        self.map = np.memmap(self.path, dtype=np.uint8, mode="r")
        size = 1 << 20
        while True:
            try:
                self.header = parse_header(bytes(self.map[:size]), file_size=int(self.map.size))
                break
            except HeaderIncomplete:
                if size >= self.map.size:
                    raise
                size *= 4

    def read(self, offset: int, size: int) -> bytes:
        return self.map[offset:offset + size]

    def tensor_bytes(self, name: str) -> np.ndarray:
        info = self.header.tensors[name]
        start = self.header.data_offset + info.offset
        return self.map[start:start + info.nbytes]


def hub_url(repository: str, revision: str, path: str) -> str:
    return f"https://huggingface.co/{repository}/resolve/{revision}/{path}"


class RemoteSource(Source):
    """A file at an immutable Hugging Face revision, read by HTTP byte range."""

    def __init__(self, repository: str, revision: str, path: str, cache: Path | None = None):
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(f"remote reads need an immutable 40-hex revision, got {revision!r}")
        self.repository, self.revision, self.path = repository, revision, path
        self.url = hub_url(repository, revision, path)
        cached = cache / f"{repository.replace('/', '__')}__{revision}__{path.replace('/', '__')}.json" if cache else None
        if cached is not None and cached.is_file():
            self.header = Header.from_json(json.loads(cached.read_text()))
            return
        self.total_size: int | None = None
        size = 1 << 20
        while True:
            data = self.read(0, size, exact=False)
            try:
                self.header = parse_header(data, file_size=self.total_size)
                break
            except HeaderIncomplete:
                if len(data) < size:
                    raise
                size *= 4
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_text(json.dumps(self.header.to_json()))

    def read(self, offset: int, size: int, exact: bool = True) -> bytes:
        """Bytes [offset, offset+size); with exact=False a read past the end of the file is cut short."""
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={offset}-{offset + size - 1}"})
        for attempt in range(RETRIES):
            try:
                chunks = []
                with urllib.request.urlopen(request, timeout=600) as response:
                    if response.status != 206:
                        raise RuntimeError(f"{self.url}: expected a partial response, got HTTP {response.status}")
                    if self.total_size is None:
                        content_range = response.headers.get("Content-Range", "")
                        if "/" in content_range:
                            total = content_range.rsplit("/", 1)[-1]
                            if total.isdigit():
                                self.total_size = int(total)
                    while block := response.read(1 << 24):
                        chunks.append(block)
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == RETRIES - 1:
                    raise
                time.sleep(2 ** attempt)
        data = b"".join(chunks)
        if exact and len(data) != size:
            raise RuntimeError(f"{self.url}: short range read ({len(data)} of {size} bytes)")
        return data


SHARD = re.compile(r"^(?P<prefix>.*)-(?P<index>\d{5})-of-(?P<count>\d{5})(?P<suffix>\.gguf)$")


def shard_paths(path: str) -> list[str]:
    """Every shard path of a split GGUF given any one of them (a single file is its own list)."""
    match = SHARD.match(path)
    if match is None:
        return [path]
    count = int(match["count"])
    return [f"{match['prefix']}-{index:05d}-of-{count:05d}{match['suffix']}" for index in range(1, count + 1)]


class Package:
    """A (possibly split) GGUF model: the first shard's metadata and every shard's tensors."""

    def __init__(self, sources: list[Source]):
        self.metadata = sources[0].header.metadata
        self.location: dict[str, Source] = {}
        for source in sources:
            for name in source.header.tensors:
                if name in self.location:
                    raise ValueError(f"tensor {name} appears in more than one shard")
                self.location[name] = source

    @staticmethod
    def local(path: Path | Sequence[Path], *, target_files: Sequence[Path] | None = None) -> "Package":
        if target_files:
            paths = [Path(item) for item in target_files]
        elif isinstance(path, (str, Path)):
            primary = Path(path)
            paths = [primary.with_name(name) for name in shard_paths(primary.name)]
        else:
            paths = [Path(item) for item in path]
            if not paths:
                raise ValueError("Package.local requires at least one GGUF path")
        return Package([LocalSource(item) for item in paths])

    @property
    def architecture(self) -> str:
        return self.metadata["general.architecture"].value

    def key(self, suffix: str, default=None):
        """Metadata `<architecture>.<suffix>`; `default` when absent (None means the key is required)."""
        key = f"{self.architecture}.{suffix}"
        if key in self.metadata:
            return self.metadata[key].value
        if default is None:
            raise KeyError(f"missing metadata {key}")
        return default

    def has(self, name: str) -> bool:
        return name in self.location

    def info(self, name: str) -> TensorInfo:
        return self.location[name].header.tensors[name]

    def raw(self, name: str) -> np.ndarray:
        return self.location[name].tensor_bytes(name)

    def tensor(self, name: str) -> np.ndarray:
        """Exact float32 values of a tensor, in NumPy order (the GGUF shape reversed)."""
        return dequantize(self.info(name), self.raw(name))

    def names(self) -> list[str]:
        return list(self.location)


def _mxfp4_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """gguf-py's MXFP4 decoder as tables over a byte: a block's scale by its E8M0 byte, and an element
    pair's low and high nibble values by their byte."""
    codes = np.arange(256, dtype=np.uint8)
    values = np.array(MXFP4.kvalues, dtype=np.int8).astype(np.float32)
    return MXFP4.e8m0_to_fp32_half(codes), values[codes & 0x0F], values[codes >> 4]


MXFP4_SCALES, MXFP4_LOW, MXFP4_HIGH = _mxfp4_tables()


def dequantize_mxfp4(blocks: np.ndarray, out: np.ndarray) -> None:
    """MXFP4 blocks [n, 17] (E8M0 scale byte, 16 bytes of nibble pairs) as float32 into `out` [n, 32]: gguf-py's
    `MXFP4.dequantize_blocks`, the same products of the same float32 factors, by table lookup (compiled, and
    free of the GIL, so expert matrices decode in parallel)."""
    mxfp4_values(blocks, MXFP4_SCALES, MXFP4_LOW, MXFP4_HIGH, out)


@numba.njit(nogil=True, cache=True)
def mxfp4_values(blocks: np.ndarray, scales: np.ndarray, low: np.ndarray, high: np.ndarray, out: np.ndarray) -> None:
    half = out.shape[1] // 2
    for b in range(blocks.shape[0]):
        scale = scales[blocks[b, 0]]
        for k in range(half):
            out[b, k] = low[blocks[b, 1 + k]] * scale
            out[b, half + k] = high[blocks[b, 1 + k]] * scale


# gguf-py's F8_E4M3 decoder as a table over a byte
F8_E4M3_VALUES = ggml_dequantize(np.arange(256, dtype=np.uint8), GGMLQuantizationType.F8_E4M3).astype(np.float32)


@numba.njit(nogil=True, cache=True)
def byte_values(codes: np.ndarray, table: np.ndarray, out: np.ndarray) -> None:
    for i in range(codes.size):
        out[i] = table[codes[i]]


@numba.njit(nogil=True, cache=True)
def bf16_bits(codes: np.ndarray, out: np.ndarray) -> None:
    """gguf-py's BF16 decoder: a value's 16 bits as the top of a float32's (`out`, their bits)."""
    for i in range(codes.size):
        out[i] = np.uint32(codes[i]) << np.uint32(16)


_ELASTIC_BASE_SHA256 = "11addebafab3ab56ee741bcc6d556fca1f5e151b0a99b3b30431527cbd065b25"
_ELASTIC_BASE_ZLIB_B64 = (
    "eNollUmOLDkMQzXBiPuf9S8KgoZ+yl5UZQwOmSIpWr+NChkxf901taIqXanrZrqbXS6ynebdbyJXLTxLp1dYfMtt"
    "bpnq325wp5VW6jMrU72jK0GFtRCTYUWbGeX9BR9vjvSIbjdfqRofTngsu1LITLz4t9I+XiDg0iRrD0rNUKTtbeuq"
    "vpxvxL1WqVixpjJ3K8/deEjtZmvhU+qEudo8n8/H/hkQ1wfMLwArNKIurZm736fVQ4k25XHZHojyqTGJ6OKLMmo/"
    "sQcO5+FI0Rk3v8Zeg2Se+OqDkkiffaJPO0C+2nQik8tGXDsAfPkAeuJa+VghmuqVm3dJ/x9gPOzZBu1nS3TTVtOz"
    "ABw0spOwCK2ilMyQ2KxroILmDZItkOmj5f07zmwUwWc+ewOs019vv4l4VwJ6784SmqijiSZbKIyAApCyQNvjL9mT"
    "vkcoPVWNSUT4c3/gYgvY5S2qThZGcBinKQiFEZyH7jxFEzHLtgiHSzR91xwes9oZV6UOnuhC0/OW8RKORKcwMF/B"
    "Ji6QZFsP8BwdgaeRUGGcdhFy84+mAm9s8uOLlSn/IRNI6MVgR32rQQG+fDxeqNtpnO4eUzQXcO6nzZ8u9PlugSlA"
    "CnkK886AbAkqTVRrvb1xwr1IROGm/fp1NIt+TQlo5ecG6HXOWZQ9jxu068HgoMGqeFuFOdH4e7AOFuMtE0m/dmA+"
    "BMJb7x53VoLk0V2DbW+msNJNugpTeX7EtVs3styU04k3WiFQ7OmpGgeNHRkJTGOYoubvFHUeJ8TfV7TPluVMO9a9"
    "2dOU+LD9zl+zK53T6EMGcMLNkwsMOIBtgPecRgfx8uH5ojrThRE0llGKYzz5wOZj9LxwRl5ZDMLrX9RcaKE5il+g"
    "MQhne/IDI7Zj0hEBNqDVcHedPtE6N+hx3EWwGuv2T15IibPSkUpUXXQ9XtA1fNwYDFrBhb4AM6BvXnGcYCJixjss"
    "UjEFCKPJR8QmhjxZRTE7SpiEcyq5Izn20T57XFIJOTV+okMDW2Efdqnt78ZRrnE4JHw0L7SHSTvfMqg3zFiVpbeC"
    "zGOWf1EIR9gJu0hCPfaSAc+NvjCVLY4E2AuShYk+m2HUueC2woXr9Qt6I6m2/5CADRv+cDQZeAcAAYRcQqRzd42T"
    "XiK/mNrLFjLY+kbj0VTY+Qcvvp74PwPkcSagMg9ab0Yv1t6bJBVyf+nejwPJmA+/wejv4p9whVa4uvYT3NH5fsfP"
    "H6ll9OB8s0QHaYWl5tLqhu+PjcnUupzIOwWIjYfb0cPvuLJi0PFQRaLVje1NdOp7/DaHqB8dOInIY4LWPzq+k+XO"
    "jm1mLA4fNCMHIc9xSsjhbw5iQxRkPi79ErowVSIWPrjovBOXq4IAsDiE1B/L5melowH4HIpifYfhLzo597ikfJIt"
    "ZzW5aGHLDh7ufzV+lf0="
)


def _elastic_base_table() -> np.ndarray:
    raw = zlib.decompress(base64.b64decode(_ELASTIC_BASE_ZLIB_B64))
    assert hashlib.sha256(raw).hexdigest() == _ELASTIC_BASE_SHA256
    return np.ascontiguousarray(np.clip(np.frombuffer(raw, dtype=np.int8).reshape(512, 4), -8, 8).astype(np.int32))


def _ue4m3_table() -> np.ndarray:
    table = np.empty(256, dtype=np.float32)
    for raw in range(256):
        b = raw & 0x7F
        if b == 0x7F:
            table[raw] = np.float32(np.nan)
        else:
            e = (b >> 3) & 0xF
            m = b & 0x7
            table[raw] = np.float32(m * (2.0 ** -9)) if e == 0 else np.float32((1.0 + m / 8.0) * (2.0 ** (e - 7)))
    return table


ELASTIC_BASE_TABLE = _elastic_base_table()
UE4M3_VALUES = _ue4m3_table()


@numba.njit(inline="always")
def _decode_trellis_bank(block: np.ndarray, bank_off: int, planes: int, base_table: np.ndarray,
                         acc: np.ndarray) -> None:
    """Decode one `TrellisBank(planes)` starting at `bank_off` into signed int32 `acc[256]`."""
    init_bytes = (10 * planes + 7) // 8
    words_off = bank_off + 1 + init_bytes
    init_bits = np.uint64(0)
    for ib in range(init_bytes):
        init_bits |= np.uint64(block[bank_off + 1 + ib]) << np.uint64(8 * ib)
    for i in range(256):
        acc[i] = 0
    for k in range(planes):
        carry = (init_bits >> np.uint64(10 * k)) & np.uint64(0x3FF)
        base_off = words_off + k * 32
        for g in range(8):
            o = base_off + 4 * g
            w = (np.uint64(block[o])
                 | (np.uint64(block[o + 1]) << np.uint64(8))
                 | (np.uint64(block[o + 2]) << np.uint64(16))
                 | (np.uint64(block[o + 3]) << np.uint64(24)))
            stream = (carry << np.uint64(32)) | w
            for q in range(8):
                raw = (stream >> np.uint64(28 - 4 * q)) & np.uint64(0x3FFF)
                sgn = raw >> np.uint64(10)
                low = raw & np.uint64(0x3FF)
                h = ((low * np.uint64(0x9E3779B1)) & np.uint64(0xFFFFFFFF)) >> np.uint64(21)
                perm = (h >> np.uint64(9)) & np.uint64(3)
                idx = h & np.uint64(511)
                dst = 32 * g + 4 * q
                for j in range(4):
                    v = base_table[idx, j ^ int(perm)]
                    u = -v if ((sgn >> np.uint64(j)) & np.uint64(1)) else v
                    acc[dst + j] = (acc[dst + j] << 1) + u
            carry = w & np.uint64(0x3FF)


@numba.njit(nogil=True, cache=True)
def elastic_values(blocks: np.ndarray, planes: int, residual_bits: int, base_table: np.ndarray,
                   ue4m3_table: np.ndarray, out: np.ndarray) -> None:
    """Decode Magnitude Elastic1..8 (and legacy EQ6/EQ8) blocks [n, block_bytes] into float32 [n, 256]."""
    init_bytes = (10 * planes + 7) // 8
    chunk0_bytes = 1 + init_bytes + 32 * planes
    acc = np.empty(256, dtype=np.int32)
    acc1 = np.empty(256, dtype=np.int32)
    for b in range(blocks.shape[0]):
        row = blocks[b]
        scale = ue4m3_table[row[0]]
        _decode_trellis_bank(row, 0, planes, base_table, acc)
        if residual_bits == 0:
            for i in range(256):
                out[b, i] = np.float32(acc[i]) * scale
        elif residual_bits > 4:
            q_planes = residual_bits - 4
            rel_scale = ue4m3_table[row[chunk0_bytes]] * np.float32(1.0 / float(64 << q_planes))
            _decode_trellis_bank(row, chunk0_bytes, q_planes, base_table, acc1)
            for i in range(256):
                out[b, i] = (np.float32(acc[i]) + rel_scale * np.float32(acc1[i])) * scale
        elif residual_bits == 4:
            rel_scale = ue4m3_table[row[chunk0_bytes]] * np.float32(0.0625)
            res_off = chunk0_bytes + 1
            for r in range(128):
                byte = int(row[res_off + r])
                q0 = 2 * (byte & 0xF) - 15
                q1 = 2 * ((byte >> 4) & 0xF) - 15
                out[b, 2 * r] = (np.float32(acc[2 * r]) + rel_scale * np.float32(q0)) * scale
                out[b, 2 * r + 1] = (np.float32(acc[2 * r + 1]) + rel_scale * np.float32(q1)) * scale


def dequantize(info: TensorInfo, raw: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """The float32 values (NumPy order) of `info`'s bytes `raw`, written into `out` (C-contiguous, as many
    elements) when given, else into a new array; always an array of their own, never a view of the file."""
    if len(raw) != info.nbytes:
        raise ValueError(f"{info.name}: {len(raw)} bytes, expected {info.nbytes}")
    block, size = quant_size(info.type)
    rows = np.asarray(raw, dtype=np.uint8).reshape(-1, info.shape[0] // block * size)
    count = int(np.prod(info.shape, dtype=np.int64))
    if out is not None and (out.dtype != np.float32 or out.size != count or not out.flags.c_contiguous):
        raise ValueError(f"{info.name}: out must be C-contiguous float32 of {count} elements, not {out.dtype} "
                         f"{out.shape}")
    values = np.empty(count, dtype=np.float32) if out is None else out.reshape(-1)
    if isinstance(info.type, ElasticType):
        planes, residual_bits, _, _ = ELASTIC_SPECS[info.type]
        elastic_values(rows.reshape(-1, size), planes, residual_bits, ELASTIC_BASE_TABLE, UE4M3_VALUES,
                       values.reshape(-1, block))
    elif info.type == GGMLQuantizationType.MXFP4:
        dequantize_mxfp4(rows.reshape(-1, size), values.reshape(-1, MXFP4.block_size))
    elif info.type == GGMLQuantizationType.F8_E4M3:
        byte_values(rows.reshape(-1), F8_E4M3_VALUES, values)
    elif info.type == GGMLQuantizationType.BF16:
        bf16_bits(rows.reshape(-1).view(np.uint16), values.view(np.uint32))
    else:
        values[:] = np.asarray(ggml_dequantize(rows, info.type), dtype=np.float32).reshape(-1)
    return values.reshape(info.array_shape)


def quantize(values: np.ndarray, kind: GGMLQuantizationType) -> np.ndarray:
    """Encode float32 values (NumPy order) to GGUF bytes shaped [rows, row bytes]."""
    from gguf.quants import quantize as ggml_quantize
    values = np.ascontiguousarray(values, dtype=np.float32)
    if kind == GGMLQuantizationType.F32:
        encoded = values.view(np.uint8)
    elif kind == GGMLQuantizationType.F16:
        encoded = values.astype(np.float16).view(np.uint8)
    else:
        encoded = ggml_quantize(values, kind)
    return encoded.reshape(-1, encoded.shape[-1])


def _string(text: str) -> bytes:
    encoded = text.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _value(kind: GGUFValueType, value, item: GGUFValueType | None) -> bytes:
    if kind in SCALARS:
        return struct.pack("<" + SCALARS[kind], value)
    if kind == GGUFValueType.STRING:
        return _string(value)
    if kind == GGUFValueType.ARRAY:
        head = struct.pack("<IQ", item, len(value))
        if item in SCALARS:
            return head + struct.pack(f"<{len(value)}{SCALARS[item]}", *value)
        return head + b"".join(_value(item, element, None) for element in value)
    raise ValueError(f"unsupported GGUF value type {kind}")


def encode_header(metadata: dict[str, Value], tensors: list[TensorInfo], alignment: int) -> bytes:
    """A GGUF v3 header, the inverse of `parse_header`, padded to `alignment`."""
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata)))
    for key, value in metadata.items():
        header += _string(key) + struct.pack("<I", value.kind) + _value(value.kind, value.value, value.item)
    for info in tensors:
        header += _string(info.name) + struct.pack(f"<I{len(info.shape)}QIQ", len(info.shape), *info.shape,
                                                   wire_type_id(info.type), info.offset)
    return bytes(header + bytes(-len(header) % alignment))


class Writer:
    """Streaming GGUF v3 writer of `encode_header`'s header: declare the tensor directory, then write
    each tensor's bytes in declaration order (so arbitrarily large tensors never sit in memory together)."""

    def __init__(self, path: Path, metadata: dict[str, Value]):
        self.path, self.metadata = Path(path), metadata
        self.alignment = metadata[ALIGNMENT_KEY].value if ALIGNMENT_KEY in metadata else DEFAULT_ALIGNMENT
        self.order: list[TensorInfo] = []
        self.offset = 0

    def declare(self, name: str, shape: tuple[int, ...], kind: TensorType) -> None:
        """`shape` in GGUF order (ne[0] first)."""
        info = TensorInfo(name, tuple(shape), kind, self.offset)
        self.order.append(info)
        self.offset += -(-info.nbytes // self.alignment) * self.alignment

    def begin(self) -> None:
        header = encode_header(self.metadata, self.order, self.alignment)
        self.stream = self.path.open("wb")
        self.stream.write(header)
        self.data_start, self.next = len(header), 0

    def write(self, name: str, data: np.ndarray | bytes) -> None:
        info = self.order[self.next]
        data = bytes(data) if isinstance(data, (bytes, bytearray)) else np.ascontiguousarray(data).view(np.uint8).tobytes()
        if name != info.name or len(data) != info.nbytes:
            raise ValueError(f"write order: got {name} ({len(data)} B), expected {info.name} ({info.nbytes} B)")
        self.stream.seek(self.data_start + info.offset)
        self.stream.write(data)
        self.next += 1

    def close(self) -> None:
        if self.next != len(self.order):
            raise ValueError(f"only {self.next} of {len(self.order)} tensors written")
        self.stream.truncate(self.data_start + self.offset)
        self.stream.close()


# Headers of immutable Hugging Face revisions, read once by byte range (synthetic templates).
HEADER_CACHE = Path.home() / ".cache" / "magnitude" / "gguf-headers"
