"""Physical native scorer records and equally framed lossless controls (little endian)."""
import hashlib
import struct
import zlib

import numpy as np


def retained(row, target, v=None):
    words = np.frombuffer(row, dtype="<u2", offset=8)
    if v is None:
        v = len(words)
    if len(words) != v + v % 2 or not (0 < v <= len(words)):
        raise ValueError("Invalid padded vocabulary width")
    padding = words[v:].tobytes()
    words = words[:v]
    scale, minimum = struct.unpack_from("<ff", row)
    if not (np.isfinite(scale) and scale >= 0 and np.isfinite(minimum) and 0 <= target < len(words)):
        raise ValueError("Invalid native row or target")
    x = words.astype(np.float32)
    unfused = np.add(np.multiply(x, np.float32(scale)), np.float32(minimum))
    fused = (x.astype(np.float64) * scale + minimum).astype(np.float32)
    if not (np.all(np.isfinite(unfused)) and np.all(np.isfinite(fused))):
        raise ValueError("Non-finite decoded log probabilities")
    active = int(np.count_nonzero(unfused > -16))
    # Binary64 followed by binary32 can double-round an exact FMA midpoint.
    # With no surrogate maximum above the cutoff, an earlier tied true FMA
    # maximum could sit outside the cutoff guard. Preserve all source words.
    if fused.max() <= np.float32(-16):
        return bytes(row), active
    keep = (np.maximum(unfused, fused) >= np.nextafter(np.float32(-16), np.float32(-np.inf)))
    keep[[target, int(np.argmax(unfused)), int(np.argmax(fused))]] = True
    out = words.copy()
    out[~keep] = 0
    return row[:8] + out.tobytes() + padding, active


def pack(row):
    """Each physical row pays length, representation tag and the original scale and minimum."""
    raw = row[8:]
    codes = np.frombuffer(raw, "<u2")
    bitmap = np.packbits(codes != 0, bitorder="little")
    values = codes[codes != 0].view("u1").reshape(-1, 2)
    alternatives = [
        raw, zlib.compress(raw, 6),
        zlib.compress(codes.view("u1").reshape(-1, 2).T.tobytes(), 6),
        zlib.compress(bitmap.tobytes() + values.T.tobytes(), 6),
    ]
    mode = min(range(len(alternatives)), key=lambda k: len(alternatives[k]))
    body = bytes([mode]) + row[:8] + alternatives[mode]
    return struct.pack("<I", len(body)) + body


def unpack(packet, v):
    if struct.unpack_from("<I", packet)[0] != len(packet)-4:
        raise ValueError("Invalid length")
    v = v + v % 2
    mode, meta, payload = packet[4], packet[5:13], packet[13:]
    raw = payload if mode == 0 else zlib.decompress(payload)
    if mode == 2:
        raw = np.frombuffer(raw, "u1").reshape(2,v).T.tobytes()
    elif mode == 3:
        nbytes = (v+7)//8
        bits = np.unpackbits(np.frombuffer(raw[:nbytes],"u1"), bitorder="little")[:v].astype(bool)
        words = np.zeros(v,dtype="<u2")
        values = np.frombuffer(raw[nbytes:],"u1").reshape(2,-1).T.copy().view("<u2").ravel()
        words[bits] = values
        raw = words.tobytes()
    elif mode not in (0,1):
        raise ValueError("Unknown physical row codec")
    if len(raw) != 2*v:
        raise ValueError("Invalid vocabulary")
    return meta + raw


def frame(chunk, positions, targets, object_hash, v):
    # Both archives use this very header. The source hash and original chunk/position
    # recover the complete fixed public evaluation context from its token table.
    if len(positions) != len(targets):
        raise ValueError("Unequal row identities")
    return (struct.pack("<4sIII32s", b"BPC1", v,chunk,len(positions), bytes.fromhex(object_hash))+
            b"".join(struct.pack("<II", j, t) for j,t in zip(positions, targets)))


def digest(data):
    return hashlib.sha256(data).hexdigest()
