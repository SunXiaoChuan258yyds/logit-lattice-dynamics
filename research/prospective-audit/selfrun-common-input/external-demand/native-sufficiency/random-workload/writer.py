"""Write/read a physical stochastic or nearest-count cache for the 64 preregistered rows."""
from collections import Counter
import hashlib
import io
import struct
import sys
import zlib

from runtime import HERE, RAW, CROSS, kernel, load, np, save, sha
sys.path.insert(0, str(CROSS))
from codec import frame

V = 248320
Q = 5*V//4
D = 1 << 40
MASS_UNIT = 1 << 47
HEADER = struct.Struct("<8sBII")
ROW = struct.Struct("<QIB")
FRAME = struct.Struct("<4sIII32s")
FILES = ["stochastic.rwc", "nearest.rwc"]


def source():
    manifest = load(CROSS/"ranges.json")
    encoded = load(CROSS/"encoded.json")
    records = {(r["chunk"], r["position"]): r for r in encoded["selected_rows"]}
    header = (RAW/"header.bin").read_bytes()
    if sha(header) != manifest["header_sha256"] or manifest["vocabulary"] != V:
        raise ValueError("Wrong source header/vocabulary")
    tokens = np.frombuffer(header, "<i4", offset=20).reshape(manifest["total_chunks"], manifest["context"])
    for c in manifest["chunks"]:
        for j in manifest["sample"][str(c)]:
            r = records[c,j]
            raw = (RAW/"packets"/str(c)/f"{j}.raw").read_bytes()
            if sha(raw) != r["native_sha256"] or tokens[c,j+1] != r["target"]:
                raise ValueError(f"Wrong source row or target at {c},{j}")
            yield c,j,r["target"],raw,r["active"]


def levels(p):
    ids = np.flatnonzero(p)
    scaled = p[ids].astype(np.float64)*MASS_UNIT
    if not np.all(np.isfinite(scaled) & (scaled >= 0) & (scaled <= 2*MASS_UNIT) & (scaled == np.floor(scaled))):
        raise ValueError("Native weights outside chargeable exact dyadic representation")
    ticks = scaled.astype(np.uint64)
    total = sum(map(int, ticks))
    if total >= 1 << 64:
        raise ValueError("Exact row mass exceeds the 64-bit field")
    # Q = 2425 * 2^7. Each product fits uint64 by the checked per-weight bound.
    product = ticks*np.uint64(Q >> 7)
    return ids, ticks, total, product >> 40, product & (D-1)


def counts(stream, base, residual, size):
    coins = stream.random_raw((size,len(base))) >> 24
    return base + (coins < residual)


def nearest(base, residual):
    return base + ((residual > D//2) | ((residual == D//2) & ((base & 1) != 0)))


def stream(c,j):
    return np.random.PCG64(np.random.SeedSequence([20261208,c,j]))


def append_varint(out, n):
    while n >= 128:
        out.append(128 + (n & 127))
        n >>= 7
    out.append(n)


def read_varint(inp):
    n = 0
    for shift in range(0,35,7):
        b = inp.read(1)
        if not b:
            break
        n |= (b[0] & 127) << shift
        if b[0] < 128 and n < 1 << 32:
            return n
    raise ValueError("Invalid uint32 varint")


def packet(mass, ids, y, v=V):
    positive = y != 0
    ids, y = ids[positive], y[positive]
    sparse = bytearray()
    previous = -1
    for idx, value in zip(map(int, ids), map(int, y)):
        append_varint(sparse, idx-previous)
        append_varint(sparse, value)
        previous = idx
    dense = np.zeros(v, dtype="<u4")
    dense[ids] = y
    alternatives = [zlib.compress(sparse, 6), zlib.compress(dense.view("u1").reshape(v,4).T.tobytes(), 6)]
    mode = min(range(2), key=lambda k:len(alternatives[k]))
    body = ROW.pack(mass,len(ids),mode)+alternatives[mode]
    return struct.pack("<I",len(body))+body


def read_exact(inp, count):
    b = inp.read(count)
    if len(b) != count:
        raise ValueError("Unexpected end of cache")
    return b


def read(data, expected_v=V):
    body, check = data[:-32], data[-32:]
    if hashlib.sha256(body).digest() != check:
        raise ValueError("Invalid SHA-256 footer")
    inp = io.BytesIO(body)
    magic, style, q, frames = HEADER.unpack(read_exact(inp, HEADER.size))
    if (magic,q) != (b"QCOUNT01",Q) or style not in (0,1):
        raise ValueError("Unexpected count cache")
    records = {}
    for _ in range(frames):
        mark,v,c,n,sha_bytes = FRAME.unpack(read_exact(inp,FRAME.size))
        if (mark,v) != (b"BPC1",expected_v):
            raise ValueError("Unexpected workload frame")
        positions = [struct.unpack("<II",read_exact(inp,8)) for _ in range(n)]
        for j,t in positions:
            size, = struct.unpack("<I",read_exact(inp,4))
            buf = read_exact(inp,size)
            mass, nnz, mode = ROW.unpack_from(buf)
            raw = zlib.decompress(buf[ROW.size:])
            if mode == 0:
                sparse = io.BytesIO(raw)
                ids, values = np.empty(nnz,"<i4"), np.empty(nnz,"<u4")
                idx = -1
                for k in range(nnz):
                    gap, value = read_varint(sparse), read_varint(sparse)
                    idx += gap
                    if gap == 0 or idx >= v or value == 0:
                        raise ValueError("Malformed sparse count")
                    ids[k], values[k] = idx,value
                if sparse.read(1):
                    raise ValueError("Excess sparse bytes")
            elif mode == 1:
                dense = np.frombuffer(raw,"u1").reshape(4,v).T.copy().view("<u4").ravel()
                ids = np.flatnonzero(dense)
                values = dense[ids]
            else:
                raise ValueError("Unknown count codec")
            if len(ids) != nnz or (c,j) in records or t >= v:
                raise ValueError("Invalid count or frame identities")
            records[c,j] = (t,sha_bytes.hex(),mass,ids,values,mode)
    if inp.read(1):
        raise ValueError("Excess frames")
    return style,records


def write():
    m = load(CROSS/"ranges.json")
    payloads = [bytearray(HEADER.pack(b"QCOUNT01", style, Q, len(m["chunks"]))) for style in range(2)]
    native = m["native_hub_sha256"]
    kinds = [Counter(), Counter()]
    with kernel() as (weights, _, meta):
        rows = list(source())
        for c in m["chunks"]:
            selected = [row for row in rows if row[0] == c]
            h = frame(c,[j for _,j,_,_,_ in selected],[t for _,_,t,_,_ in selected],native,V)
            for buf in payloads:
                buf.extend(h)
            for _,j,t,raw,k in selected:
                ids, _, mass, base, res = levels(weights(raw,V))
                if len(ids) != k:
                    raise ValueError("Unexpected active set")
                for buf, y in zip(payloads, [counts(stream(c,j),base,res,1)[0],nearest(base,res)]):
                    buf.extend(packet(mass,ids,y))
        archives = []
        for style, buf in enumerate(payloads):
            buf += hashlib.sha256(buf).digest()
            name = FILES[style]
            path = HERE/name
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(buf)
            tag, records = read(tmp.read_bytes())
            if tag != style or len(records) != len(rows):
                raise ValueError("Invalid reconstructed sample")
            for c,j,t,raw,k in rows:
                ids, _, mass, base, res = levels(weights(raw,V))
                y = counts(stream(c,j),base,res,1)[0] if style == 0 else nearest(base,res)
                rt,rs,rm,ri,rv,mode = records[c,j]
                if (rt,rs,rm)!=(t,native,mass) or not np.array_equal(ri,ids[y!=0]) or not np.array_equal(rv,y[y!=0]):
                    raise ValueError("Physical count round trip failed")
                kinds[style][mode] += 1
            tmp.replace(path)
            archives.append(dict(file=name,bytes=len(buf),sha256=sha(buf),modes=kinds[style]))
    groups = [r for r in load(CROSS/"encoded.json")["groups"] if r["frame"]=="sample"]
    receipt = dict(Q=Q,V=V,rows=len(rows),source_sha256=native,archives=archives,
                   effective_native_bytes=sum(r["effective_bytes"] for r in groups),
                   lossless_native_bytes=sum(r["native_bytes"] for r in groups),runtime=meta)
    save(HERE/"archives.json",receipt)
    print([(a["file"],a["bytes"]) for a in archives],flush=True)


if __name__=="__main__":
    write()

