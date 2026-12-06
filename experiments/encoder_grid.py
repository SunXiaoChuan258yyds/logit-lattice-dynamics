"""Choose adjacent codes in affine group grids, then pack and decode real packets."""

import struct

import numpy as np

RULES = ("nearest", "exact", "midpoint", "fraction")


def upward_scale(values):
    q = values.astype(np.float32)
    return np.where(q.astype(float) < values, np.nextafter(q, np.float32(np.inf)), q)


def grid(y, real, p, bits):
    k = len(y)
    nlevels = (1 << bits) - 1
    blocks = np.pad(y, (0, (-k) % 64), mode="edge").reshape(-1, 64)
    first = blocks.min(axis=1).astype("<f4")
    scales = upward_scale((blocks.max(axis=1) - first.astype(float)) / nlevels).astype("<f4")
    origins = np.repeat(first.astype(float), 64)[:k]
    steps = np.repeat(scales.astype(float), 64)[:k]
    loc = (y - origins) / np.where(steps > 0, steps, 1.0)
    low = np.floor(loc).clip(0, nlevels).astype(np.uint8)
    high = np.ceil(loc).clip(0, nlevels).astype(np.uint8)
    lv = origins + steps * low
    hv = origins + steps * high
    if np.any(lv > y) or np.any(hv < y):
        raise ValueError("Adjacent codes fail to bracket the rounded centering input")
    lower = lv - real
    upper = hv - real
    flexible = np.flatnonzero(high != low)
    w = upper[flexible] - lower[flexible]
    return dict(
        k=k,
        bits=bits,
        first=first,
        scales=scales,
        loc=loc,
        low=low,
        high=high,
        flexible=flexible,
        width=w,
        lower=lower,
        upper=upper,
        base_exp=float(np.sum(p * np.expm1(lower))),
        base_mean=float(np.sum(p * lower)),
        inc_exp=p[flexible] * np.exp(lower[flexible]) * np.expm1(w),
        inc_mean=p[flexible] * w,
    )


def choose(info, rule):
    if rule == "nearest":
        return np.rint(info["loc"]).clip(0, (1 << info["bits"]) - 1).astype(np.uint8), None, None
    ix = info["flexible"]
    w = info["width"]
    l = info["lower"][ix]
    if rule == "exact":
        key = l + np.log(np.expm1(w) / w)
    elif rule == "midpoint":
        key = l + w / 2
    elif rule == "fraction":
        key = -(info["loc"][ix] - info["low"][ix])
    else:
        raise ValueError(rule)
    order = np.argsort(key, kind="stable")
    exp_mean = info["base_exp"] + np.r_[0.0, np.cumsum(info["inc_exp"][order])]
    mean = info["base_mean"] + np.r_[0.0, np.cumsum(info["inc_mean"][order])]
    values = np.log1p(exp_mean) - mean
    n = int(np.argmin(values))
    codes = info["low"].copy()
    take = ix[order[:n]]
    codes[take] = info["high"][take]
    return codes, n, float(values[n])


def encode_grid(info, rule):
    codes, n, pred = choose(info, rule)
    width = info["bits"]
    bits = ((codes[:, None] >> np.arange(width, dtype=np.uint8)) & 1).ravel()
    payload = (
        bytes([width])
        + np.stack((info["first"], info["scales"]), axis=1).astype("<f4").tobytes()
        + np.packbits(bits, bitorder="little").tobytes()
    )
    return payload, n, pred


def decode_grid(packet, k):
    width = packet[0]
    groups = (k + 63) // 64
    if len(packet) != 1 + 8 * groups + (k * width + 7) // 8:
        raise ValueError("Invalid affine packet length")
    meta = np.frombuffer(packet, dtype="<f4", count=2 * groups, offset=1).reshape(-1, 2).astype(float)
    data = np.frombuffer(packet, dtype=np.uint8, offset=1 + 8 * groups)
    bits = np.unpackbits(data, bitorder="little", count=k * width).reshape(-1, width)
    codes = np.sum(bits << np.arange(width, dtype=np.uint8), axis=1, dtype=np.uint16)
    return np.repeat(meta[:, 0], 64)[:k] + np.repeat(meta[:, 1], 64)[:k] * codes


def encode_tail(p, lp, size):
    k = min((size - 7) // 6, len(p) - 1)
    if not 0 <= k < 65536 or len(p) > 65536:
        raise ValueError("Unsupported top-k packet")
    order = np.argsort(-p, kind="stable")
    keep = order[:k]
    rest = order[k:]
    tail = np.log(p[rest].sum() / len(rest))
    records = np.empty(k, dtype=[("index", "<u2"), ("logp", "<f4")])
    records["index"] = keep
    records["logp"] = lp[keep]
    payload = struct.pack("<BHf", 128, k, float(tail)) + records.tobytes()
    return payload + bytes(size - len(payload))


def decode_tail(packet, k):
    tag, n, tail = struct.unpack_from("<BHf", packet)
    assert tag == 128
    records = np.frombuffer(packet, dtype=[("index", "<u2"), ("logp", "<f4")], count=n, offset=7)
    out = np.full(k, tail, dtype=float)
    out[records["index"]] = records["logp"]
    return out
