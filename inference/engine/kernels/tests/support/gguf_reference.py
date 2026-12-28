#!/usr/bin/env python3
"""Reference dequantization of GGUF tensor types, from gguf-py (`gguf.quants`,
at the revision the `inference/evaluation` workspace pins), for the engine's
import tests.

`vectors DIR` writes one `<TYPE>.bin` per weight type the engine imports on
its own: seeded random blocks of the codes a GGUF file can hold whose
reference values are all finite, then those values. The file is the
little-endian u32 block count, the blocks' bytes, and their f32 values.
`engine/kernels/tests/import_residency.rs` checks the registry's conversion
and decode of every type against them.

`dump GGUF DIR` writes real tensors of a GGUF file (their first `--rows`
rows) with their reference values, for the ignored real-tensor test.

Run with `uv run --project inference/evaluation/references python -I` and
this file's path."""

import argparse
import base64
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
from gguf import GGUFReader
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType as T
from gguf.quants import dequantize

BLOCKS = 16
# Types that are not weight formats: activation-side blocks no producer
# writes as tensors, and the dense and integer types.
NOT_WEIGHTS = {T.Q8_1, T.Q8_K, T.F64, T.I8, T.I16, T.I32, T.I64, T.F32, T.F16, T.BF16}
# Weight types without vectors of their own: F8_E4M3, which the engine imports
# only under a scale grid, UE8M0 or F32 (`import_residency.rs` assembles those
# blocks).
NOT_VECTORED = {T.F8_E4M3}

# Magnitude-native Elastic (Matryoshka SignSwap trellis) weight types:
# Single-bank `EQ1..EQ4`: [TrellisBank(p)] -> 35/68/101/134 B
# Dual-Bank `EQ5..EQ8`: [TrellisBank(4) | TrellisBank(p-4)] -> 169/202/235/268 B
# Legacy compat `EQ6_LEGACY`/`EQ8_LEGACY`: [TrellisBank(2/4) | S_lo_rel | 128B 4-bit odd] -> 197/263 B
# `refinement_kind`: 0 = single-bank, 4 = legacy 4-bit odd residual, 5..8 = Dual-Bank (`q = kind - 4`).
ELASTIC_TYPES = (
    ("EQ1", 1, 0, 256, 35),
    ("EQ2", 2, 0, 256, 68),
    ("EQ3", 3, 0, 256, 101),
    ("EQ4", 4, 0, 256, 134),
    ("EQ5", 4, 5, 256, 169),
    ("EQ6", 4, 6, 256, 202),
    ("EQ7", 4, 7, 256, 235),
    ("EQ8", 4, 8, 256, 268),
    ("EQ6_LEGACY", 2, 4, 256, 197),
    ("EQ8_LEGACY", 4, 4, 256, 263),
)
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


def _elastic_base_table():
    raw = zlib.decompress(base64.b64decode(_ELASTIC_BASE_ZLIB_B64))
    assert hashlib.sha256(raw).hexdigest() == _ELASTIC_BASE_SHA256
    return np.clip(np.frombuffer(raw, dtype=np.int8).reshape(512, 4), -8, 8).astype(np.int32)


def _ue4m3_to_f32(byte):
    b = int(byte) & 0x7F
    if b == 0x7F:
        return np.float32(np.nan)
    e = (b >> 3) & 0xF
    m = b & 0x7
    if e == 0:
        return np.float32(m * (2.0**-9))
    return np.float32((1.0 + m / 8.0) * (2.0 ** (e - 7)))


def _decode_trellis_bank(block, bank_off, planes, base_table):
    init_bytes = (10 * planes + 7) // 8
    init_bits = int.from_bytes(block[bank_off + 1 : bank_off + 1 + init_bytes].tobytes(), "little")
    words_off = bank_off + 1 + init_bytes
    acc = np.zeros(256, dtype=np.int32)
    for k in range(planes):
        carry = (init_bits >> (10 * k)) & 0x3FF
        plane = np.frombuffer(
            block[words_off + k * 32 : words_off + (k + 1) * 32].tobytes(), dtype="<u4"
        )
        u_k = np.empty(256, dtype=np.int32)
        for g in range(8):
            w = int(plane[g])
            stream = (carry << 32) | w
            for q in range(8):
                raw = (stream >> (28 - 4 * q)) & 0x3FFF
                sgn = raw >> 10
                low = raw & 0x3FF
                h = ((low * 0x9E3779B1) & 0xFFFFFFFF) >> 21
                perm = (h >> 9) & 3
                idx = h & 511
                for j in range(4):
                    v = int(base_table[idx, j ^ perm])
                    u_k[32 * g + 4 * q + j] = -v if ((sgn >> j) & 1) else v
            carry = w & 0x3FF
        acc = (acc << 1) + u_k
    return acc


def dequantize_elastic(block, planes, residual_bits, base_table):
    scale = _ue4m3_to_f32(block[0])
    init_bytes = (10 * planes + 7) // 8
    acc = _decode_trellis_bank(block, 0, planes, base_table)
    out = acc.astype(np.float32) * scale
    if residual_bits > 4:
        chunk0_bytes = 1 + init_bytes + 32 * planes
        q_planes = residual_bits - 4
        rel_scale = _ue4m3_to_f32(block[chunk0_bytes]) * np.float32(1.0 / float(64 << q_planes))
        acc1 = _decode_trellis_bank(block, chunk0_bytes, q_planes, base_table)
        out = (acc.astype(np.float32) + rel_scale * acc1.astype(np.float32)) * scale
    elif residual_bits > 0:
        chunk0_bytes = 1 + init_bytes + 32 * planes
        rel_scale = _ue4m3_to_f32(block[chunk0_bytes]) * np.float32(0.0625)
        q_lo = np.empty(256, dtype=np.int32)
        res_bytes = block[chunk0_bytes + 1 : chunk0_bytes + 1 + 32 * residual_bits]
        if residual_bits == 2:
            for b in range(64):
                byte = int(res_bytes[b])
                for j in range(4):
                    q_lo[4 * b + j] = 2 * ((byte >> (2 * j)) & 0x3) - 3
        elif residual_bits == 4:
            for b in range(128):
                byte = int(res_bytes[b])
                q_lo[2 * b] = 2 * (byte & 0xF) - 15
                q_lo[2 * b + 1] = 2 * ((byte >> 4) & 0xF) - 15
        else:
            raise ValueError(f"unsupported residual_bits={residual_bits}")
        out = (acc.astype(np.float32) + rel_scale * q_lo.astype(np.float32)) * scale
    return out.astype(np.float32)


def reference(data, qtype):
    # Random blocks may hold NaN or infinite scales; `vectors` draws again.
    with np.errstate(invalid="ignore", over="ignore"):
        return dequantize(data, qtype).astype(np.float32).reshape(-1)


def vectors(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for qtype in T:
        if qtype in NOT_WEIGHTS or qtype in NOT_VECTORED:
            continue
        values_per_block, bytes_per_block = GGML_QUANT_SIZES[qtype]
        rng = np.random.default_rng(zlib.crc32(qtype.name.encode()))
        blocks, values = [], []
        while len(blocks) < BLOCKS:
            block = rng.integers(0, 256, bytes_per_block, dtype=np.uint8)
            if qtype == T.NVFP4:
                # Its four UE4M3 scales over the codes ggml's quantizer writes
                # (`ggml_fp32_to_ue4m3`: 0x00 ..= 0x7e). The engine decodes
                # UE4M3 as NVFP4 hardware does (0x7f NaN, sign ignored), where
                # ggml decodes 0x7f as 0 and 0xff as 240, which no file holds.
                block[:4] = rng.integers(0, 0x7F, 4, dtype=np.uint8)
            decoded = reference(block, qtype)
            assert decoded.shape == (values_per_block,), qtype.name
            if np.isfinite(decoded).all():
                blocks.append(block)
                values.append(decoded)
        with open(directory / f"{qtype.name}.bin", "wb") as out:
            out.write(struct.pack("<I", BLOCKS))
            out.write(np.concatenate(blocks).tobytes())
            out.write(np.concatenate(values).astype("<f4").tobytes())
    base_table = _elastic_base_table()
    for name, planes, residual_bits, values_per_block, bytes_per_block in ELASTIC_TYPES:
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        blocks, values = [], []
        while len(blocks) < BLOCKS:
            block = rng.integers(0, 256, bytes_per_block, dtype=np.uint8)
            block[0] = rng.integers(0, 0x7F, dtype=np.uint8)
            if residual_bits > 0:
                init_bytes = (10 * planes + 7) // 8
                chunk0_bytes = 1 + init_bytes + 32 * planes
                block[chunk0_bytes] = rng.integers(0, 0x7F, dtype=np.uint8)
            decoded = dequantize_elastic(block, planes, residual_bits, base_table)
            assert decoded.shape == (values_per_block,), name
            if np.isfinite(decoded).all():
                blocks.append(block)
                values.append(decoded)
        with open(directory / f"{name}.bin", "wb") as out:
            out.write(struct.pack("<I", BLOCKS))
            out.write(np.concatenate(blocks).tobytes())
            out.write(np.concatenate(values).astype("<f4").tobytes())


def dump(gguf_path, directory, rows):
    directory.mkdir(parents=True, exist_ok=True)
    index = []
    for tensor in GGUFReader(gguf_path).tensors:
        qtype = T(tensor.tensor_type)
        if qtype in NOT_WEIGHTS or len(tensor.shape) != 2:
            continue
        k = int(tensor.shape[0])
        values_per_block, bytes_per_block = GGML_QUANT_SIZES[qtype]
        row_bytes = k // values_per_block * bytes_per_block
        taken = min(rows, int(tensor.shape[1]))
        data = np.asarray(tensor.data).reshape(-1)[: taken * row_bytes].view(np.uint8)
        stem = tensor.name.replace("/", "_")
        (directory / f"{stem}.blocks").write_bytes(data.tobytes())
        (directory / f"{stem}.values").write_bytes(reference(data, qtype).astype("<f4").tobytes())
        index.append(f"{qtype.name}\t{taken}\t{k}\t{stem}")
    (directory / "index.tsv").write_text("\n".join(index) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("vectors").add_argument("directory", type=Path)
    dumping = commands.add_parser("dump")
    dumping.add_argument("gguf", type=Path)
    dumping.add_argument("directory", type=Path)
    dumping.add_argument("--rows", type=int, default=64)
    arguments = parser.parse_args()
    if arguments.command == "vectors":
        vectors(arguments.directory)
    else:
        dump(arguments.gguf, arguments.directory, arguments.rows)


if __name__ == "__main__":
    main()
