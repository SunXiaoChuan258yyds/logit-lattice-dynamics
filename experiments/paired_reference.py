"""Encode and score fixed-byte reference packets independently of future models.

All PACK bytes are charged per position, including deterministic padding.
Candidate columns share the same random packet. Inputs are finite native logits.
"""
import numpy as np

from rank_consumer import encode_teacher, cached_kld_rows

PACK = 3076
SEEDS = 32
HEAD = 256
STOCHASTIC = ("residual", "iid", "k3", "head_tail")


def normalized(logits):
    z = np.asarray(logits, dtype=np.float64)
    shifted = z - z.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def sparse_probabilities(ids, head, vocab):
    q = np.exp(np.asarray(head, dtype=np.float64))
    tail = max(-np.expm1(-1e-7), 1.0-q.sum())/(vocab-len(ids))
    a = np.full(vocab, tail, dtype=np.float64)
    a[ids] = q
    return a/a.sum()


def from_bits(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


class Layout:
    def __init__(self, fields):
        self.dtype = np.dtype(fields, align=False)
        if self.dtype.itemsize > PACK:
            raise ValueError("Packet budget exceeded")
        pad = PACK-self.dtype.itemsize
        if pad:
            self.dtype = np.dtype(fields+[("padding", "u1", (pad,))], align=False)

    def empty(self):
        return np.zeros(SEEDS, dtype=self.dtype)

    def decode(self, data):
        if not len(data) or len(data)%PACK:
            raise ValueError("Incomplete packet record")
        return np.frombuffer(data, dtype=self.dtype)


def layouts(vocab):
    dt = "<u2" if vocab <= 65536 else "<u4"
    w = np.dtype(dt).itemsize
    head = [("ids", dt, (HEAD,)), ("loghead","<u2",(HEAD,))]
    f = [("t","<f4")]
    def residual_fields(n):
        return [("pos",dt,(n,)),("neg",dt,(n,))]
    n = (PACK-4-HEAD*(w+2))//(2*w)
    tcount = (PACK-4-HEAD*(w+4))//w
    kn = PACK//(w+4)
    return dict(residual=Layout(head+f+residual_fields(n)),
                anchor=Layout(f+residual_fields((PACK-4)//(2*w))),
                iid=Layout([("ids",dt,(PACK//w,))]),
                k3=Layout([("ids",dt,(kn,)),("logp","<f4",(kn,))]),
                head_tail=Layout([("ids",dt,(HEAD,)),("prob","<f4",(HEAD,)),
                                  ("mass","<f4"),("tail",dt,(tcount,))]))


def write_row(z, row, domain, anchor_z=None, *, stratified=False):
    lp = normalized(z)
    p = np.exp(lp)
    forms = layouts(len(p))
    ids, head = encode_teacher(z, HEAD)
    a = sparse_probabilities(ids, head, len(p))
    active = list(STOCHASTIC) + (["anchor"] if anchor_z is not None else [])
    packets = {name:forms[name].empty() for name in active}
    packets["residual"]["ids"] = ids
    packets["residual"]["loghead"] = (head.view(np.uint32) >> 16).astype("<u2")
    packets["head_tail"]["ids"] = ids
    packets["head_tail"]["prob"] = p[ids]
    tail = p.copy()
    tail[ids] = 0
    packets["head_tail"]["mass"] = tail.sum()
    centers = {"residual":a}
    if anchor_z is not None:
        centers["anchor"] = np.exp(normalized(anchor_z))
    sampling = {}
    for name, center in centers.items():
        r = p-center
        pos, neg = np.maximum(r,0), np.maximum(-r,0)
        t = (pos.sum()+neg.sum())/2
        packets[name]["t"] = t
        if min(pos.sum(),neg.sum()) == 0:
            if t > 1e-13:
                raise ArithmeticError("Unbalanced signed measure")
            packets[name]["t"] = 0
            sampling[name] = None
        else:
            sampling[name] = (pos,neg)
    # One PCG64 substream per domain, model-independent row, codec, and packet seed.
    # Construct all CDFs once per row and reuse for the 32 independent draws.
    def cdf(v):
        x=np.cumsum(v,dtype=np.float64)
        return x/x[-1]
    cdfs = {"iid":cdf(p),"k3":cdf(p),"head_tail":cdf(tail)}
    for name, sides in sampling.items():
        if sides is not None:
            cdfs[name] = tuple(cdf(v) for v in sides)
    for codec,name in enumerate(active):
        rec = packets[name]
        for seed in range(SEEDS):
            rng = np.random.default_rng(np.random.SeedSequence([20261207,domain,row,codec,seed]))
            def sample(x,n):
                draws = rng.random(n)
                if stratified:
                    # index = floor((k * 2**53 + uniform_word) / n), without overflow.
                    grid = 1 << 53
                    quotient, remainder = divmod(grid, n)
                    k = np.arange(n, dtype=np.uint64)
                    word = (draws * grid).astype(np.uint64)
                    index = k * quotient + (k * remainder + word) // n
                    draws = index.astype(np.float64) / grid
                return np.searchsorted(x, draws, side="right")
            if name in centers:
                if sampling[name] is not None:
                    for side,x in zip(("pos","neg"),cdfs[name]):
                        rec[side][seed] = sample(x,rec[side].shape[-1])
            elif name=="head_tail":
                rec["tail"][seed] = sample(cdfs[name],rec["tail"].shape[-1])
            else:
                loc = sample(cdfs[name],rec["ids"].shape[-1])
                rec["ids"][seed] = loc
                if name=="k3":
                    rec["logp"][seed] = lp[loc]
    return {name:rec.tobytes() for name,rec in packets.items()}


def read_row(blobs, qlog, anchor_z=None):
    """Reader uses only actual packet bytes, candidate log probabilities and optional anchor."""
    qlog=np.asarray(qlog,dtype=np.float64)
    vocab=qlog.shape[1]
    scores={}
    widths={}
    all_forms=layouts(vocab)
    for name,blob in blobs.items():
        rec=all_forms[name].decode(blob)
        if name in ("residual","anchor"):
            if np.any(rec["t"] != rec["t"][0]):
                raise ValueError("Packet seeds must encode the same row radius")
            if name=="residual" and (np.any(rec["ids"]!=rec["ids"][0]) or np.any(rec["loghead"]!=rec["loghead"][0])):
                raise ValueError("Packet seeds must encode the same head")
            if name=="anchor":
                center=np.exp(normalized(anchor_z))
            else:
                center=sparse_probabilities(rec["ids"][0],from_bits(rec["loghead"][0]),vocab)
            ce=(-qlog)@center
            scores[name+"_only"]=ce[None,:]
            # [models, seeds, samples], then transpose to packet-major output.
            correction=(qlog[:,rec["neg"]]-qlog[:,rec["pos"]]).mean(axis=-1).T
            scores[name]=ce[None,:]+rec["t"][:,None]*correction
            widths[name]=(float(rec["t"][0]), rec["pos"].shape[-1])
        elif name=="iid":
            scores[name]=-qlog[:,rec["ids"]].mean(axis=-1).T
        elif name=="k3":
            diff=qlog[:,rec["ids"]]-rec["logp"].astype(np.float64)[None,:,:]
            scores[name]=(np.expm1(diff)-diff).mean(axis=-1).T
        elif name=="head_tail":
            if np.any(rec["ids"]!=rec["ids"][0]) or np.any(rec["prob"]!=rec["prob"][0]):
                raise ValueError("Packet seeds must encode the same head")
            ce=-(qlog[:,rec["ids"][0]]@rec["prob"][0].astype(np.float64))
            scores[name]=ce[None,:]-rec["mass"][:,None]*qlog[:,rec["tail"]].mean(axis=-1).T
    return scores,widths
