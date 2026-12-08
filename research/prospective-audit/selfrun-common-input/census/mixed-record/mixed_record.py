"""The registered shared-header, high-budget mixed record. No dense teacher input."""
import hashlib
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qeval-certificate"))
from qeval_bounds import Row, physical, r, read_records
from peak_support import tables


def encode(source, destination, doc, n, v, rows_sha, receipt):
    """Transcode two authenticated low-budget inputs into one independently readable file."""
    if v % 2:
        raise ValueError("Even vocab size required for packed nibbles")
    bits, heads, codes = next(r.native_rows(source, doc, n, v, rows_sha, receipt["native"]))
    r.require(bits == 4, "Wrong native prefix")
    sparse = read_records(source / f"{doc}.q4", rows_sha=rows_sha, doc=doc, n=n, v=v,
                          bits=4, receipt=receipt["topk"]["4"])
    k = v // 24
    data = bytearray(r.document_header(b"SCM8", n, v, rows_sha, doc))
    for j, (ids, logs, _) in enumerate(sparse):
        r.require(len(ids) >= k, "Not enough sparse coordinates")
        data.extend(heads[j].astype("<f4").tobytes())
        data.extend(r.pack4(codes[j]))
        data.extend(ids[:k].astype("<i8").tobytes())
        data.extend(logs[:k].astype("<f4").tobytes())
    r.require(len(data) == r.WIRE.size + n*(8+v//2+12*k) <= receipt["native"]["8"]["bytes"],
              "Record exceeds its cap")
    if destination.exists():
        r.require(destination.read_bytes() == data, "Existing mixed record differs")
    else:
        destination.parent.mkdir(parents=True,exist_ok=True)
        with destination.open("xb") as stream:
            stream.write(data)
    return {"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest(),"k":k}


def decode(path, doc, n, v, rows_sha, receipt):
    raw = path.read_bytes()
    k = v // 24
    stride = 8 + v//2 + 12*k
    r.require(receipt == {"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest(),"k":k}
              and len(raw)==r.WIRE.size+n*stride
              and raw[:r.WIRE.size]==r.document_header(b"SCM8",n,v,rows_sha,doc),
              "Mixed record identity or framing differs")
    for j in range(n):
        off = r.WIRE.size + j*stride
        head = np.frombuffer(raw,"<f4",2,off)
        start = off+8
        codes = r.unpack4(raw[start:start+v//2])
        start += v//2
        ids = np.frombuffer(raw,"<i8",k,start)
        logp = np.frombuffer(raw,"<f4",k,start+8*k)
        yield float(head[0]),codes,ids,logp


def point_weights(scale, codes, ids, logp):
    v = len(codes)
    head = np.exp(logp.astype(float))
    head_sum = math.fsum(head)
    if head_sum > 1:
        head /= head_sum
    rest = max(0.,1-head_sum)
    if 2**-30 <= scale <= 32/65535:
        lo,hi = r.weight_table(scale,4)
        tail = lo[codes]+hi[codes]
    else:
        tail = np.ones(v,dtype=float)
    tail[ids] = 0.
    tail *= rest / math.fsum(tail)
    tail[ids] = head
    return tail


def feasible(scale, codes, ids, logp, mode):
    # The head reader discards the upstream residual; 0 is a syntactic argument
    # to the original validation interface and supplies no constraint on the tail.
    sparse = physical(ids,logp,np.float32(0.),len(codes),mode)
    if not 2**-30 <= scale <= 32/65535:
        return sparse
    lo,hi,peak_floor = tables(scale,4)
    top = hi[-1]
    lower = np.maximum(sparse.lower,np.nextafter(lo[codes]/top,0.))
    upper = np.minimum(sparse.upper,np.nextafter(hi[codes]/peak_floor,np.inf))
    r.require(np.all(lower<=upper),"Incompatible sparse and native weight bounds")
    return Row(len(codes),np.arange(len(codes)),lower,upper,1.,sparse.minimum,sparse.maximum)
