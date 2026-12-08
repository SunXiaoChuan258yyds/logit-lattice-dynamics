"""Packet-only bounds for physical qeval top-K records; ideal() is a separate oracle."""
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import sys

import numpy as np

STUDY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STUDY))
import readers as r
from verified_storage import exp_hat, pair_sum


def read_records(path, *, rows_sha, doc, n, v, bits, receipt):
    """Return (IDs, FP32 log probabilities, FP32 computed residual) in row order."""
    path = Path(path)
    raw = path.read_bytes()
    k = r.topk_width(v,bits)
    stride = k*12+4
    if (bits not in (4,8) or len(raw)!=r.WIRE.size+n*stride or
        receipt!=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),k=k) or
        raw[:r.WIRE.size]!=r.document_header(f"SCQ{bits}".encode(),n,v,rows_sha,doc)):
        raise ValueError("Unregistered qeval packet or mismatched shape / bytes / digest")
    rows = []
    for i in range(n):
        off = r.WIRE.size+i*stride
        ids = np.frombuffer(raw,"<i8",k,off)
        logs = np.frombuffer(raw,"<f4",k,off+8*k)
        tail = np.frombuffer(raw,"<f4",1,off+12*k)[0]
        rows.append((ids,logs,tail))
    return rows


def exp_bounds(x):
    """Boxes for exact exp of binary64 endpoints. Below -64 keep [0, upper(-64)]."""
    x = np.asarray(x,dtype=float)
    if not np.isfinite(x).all() or np.max(x)>64:
        raise ValueError("Invalid exponential upper endpoint")
    val = exp_hat(np.maximum(x,-64))
    lo = np.where(x < -64,0.,np.nextafter(val*(1.-2**-44),0.))
    hi = np.nextafter(val*(1.+2**-44),np.inf)
    return lo,hi


@dataclass
class Contrast:
    d: np.ndarray
    order: np.ndarray
    offset: tuple


def prepare_pair(a,b,za=None,zb=None):
    """KL(teacher||a) minus KL(teacher||b). Pass existing certified logZ intervals."""
    a,b = np.asarray(a),np.asarray(b)
    if (a.ndim!=1 or b.shape!=a.shape or a.dtype!=np.float32 or b.dtype!=np.float32 or
        not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Two finite aligned FP32 candidate rows required")
    if za is None:
        za = r.certified_softmax(a)[2]
    if zb is None:
        zb = r.certified_softmax(b)[2]
    d,offset = r.contrast_with_partitions(a.astype(float),b.astype(float),za,zb)
    return Contrast(d,np.argsort(d,kind="stable"),offset)


class Row:
    """Relative-weight boxes with a jointly constrained total mass."""
    def __init__(self,v,ids,lower,upper,tail_cap,smin,smax):
        self.v = v
        self.ids = ids
        self.lower = np.zeros(v,dtype=float)
        self.upper = np.full(v,tail_cap,dtype=float)
        self.lower[ids],self.upper[ids] = lower,upper
        self.capacity = self.upper-self.lower
        self.minimum = max(smin,math.nextafter(pair_sum(self.lower)*(1.-2**-43),0.))
        self.box_maximum = math.nextafter(pair_sum(self.upper)*(1.+2**-43),math.inf)
        self.maximum = min(smax,self.box_maximum)
        if (not 0 < self.minimum <= self.maximum or np.any(self.capacity<0) or
            not np.isfinite(self.capacity).all() or not math.isfinite(self.box_maximum)):
            raise ValueError("Inconsistent observation or invalid normalization interval")

    def support(self,d,descending):
        # Greedy filling finds an approximate minimizer of the dual bound.
        # Only the separately rounded residual below is used as evidence.
        cap = self.capacity[descending]
        sorted_d = d[descending]
        base = float(np.sum(self.lower))
        moment = float(np.sum(self.lower*d))
        mass = base+np.cumsum(cap)
        moment_after = moment+np.cumsum(cap*sorted_d)
        positive = mass>0
        ratios = np.divide(moment_after,mass,out=np.full_like(mass,-np.inf),where=positive)
        j = int(np.argmax(ratios))
        optimal_mass,mu = mass[j],ratios[j]
        if base>0 and moment/base >= mu:
            optimal_mass,mu = base,moment/base
        if optimal_mass<self.minimum or optimal_mass>self.maximum:
            target = self.minimum if optimal_mass<self.minimum else self.maximum
            j = min(int(np.searchsorted(mass,target)),len(d)-1)
            mu = sorted_d[j]
        mu = float(mu)
        diff = d-mu
        weights = np.where(diff>=0,self.upper,self.lower)
        residual = pair_sum(weights*diff)
        size = max(1.,abs(mu),float(np.max(np.abs(d))))
        err = 2**-40*size*self.box_maximum
        upper = math.nextafter(residual+err,math.inf)
        denom = self.minimum if upper>=0 else self.maximum
        q = math.nextafter(upper/denom,math.inf)
        return min(float(np.max(d)),math.nextafter(mu+q,math.inf))

    def pair(self,contrast):
        if contrast.d.shape!=(self.v,):
            raise ValueError("Contrast vocabulary differs")
        lo = -self.support(-contrast.d,contrast.order)
        hi = self.support(contrast.d,contrast.order[::-1])
        return (math.nextafter(lo+contrast.offset[0],-math.inf),math.nextafter(hi+contrast.offset[1],math.inf))


def physical(ids,logp,tail,v,mode="offset"):
    """Use only qeval bytes. avx2 additionally assumes the documented pinned-kernel contract."""
    ids,lp = np.asarray(ids),np.asarray(logp)
    if (not 1<len(ids)<v<=2**24 or ids.ndim!=1 or ids.dtype.kind not in "iu" or
        int(ids.min())<0 or int(ids.max())>=v or len(np.unique(ids))!=len(ids) or
        lp.shape!=ids.shape or lp.dtype!=np.float32 or not np.isfinite(lp).all() or
        np.any(lp[1:]>lp[:-1]) or not 0<=float(tail)<=1 or mode not in ("offset","avx2")):
        raise ValueError("Invalid qeval observation")
    lp = lp.astype(float)
    c = -float(lp[0])
    center = lp+c
    rad = (np.abs(lp)+abs(c)+1.)*2**-20
    lower = exp_bounds(np.minimum(0.,np.nextafter(center-rad,-np.inf)))[0]
    upper = np.minimum(1.,exp_bounds(np.minimum(0.,np.nextafter(center+rad,np.inf)))[1])
    smin,smax = 1.,float(v)
    if mode=="avx2":
        if v not in (49152,65536,151936) or not -1<=c<=32:
            raise ValueError("AVX2 contract implemented for the three registered vocabularies only")
        # Each lane has at most ceil(V/8) summands; 16 additional reductions
        # and 160 units cover the exponent and log stages and tiny terms.
        eps = (math.ceil(v/8)+16+160)*2**-24/(1.-2**-24)
        smin = max(smin,float(exp_bounds(np.array([math.nextafter(c-eps,-math.inf)]))[0][0]))
        smax = min(smax,float(exp_bounds(np.array([math.nextafter(c+eps,math.inf)]))[1][0]))
    return Row(v,ids,lower,upper,float(upper[-1]),smin,smax)


def ideal(teacher_row,k):
    """Numerical outer enclosure of the ideal exact-head observation. Requires dense teacher."""
    z = np.asarray(teacher_row)
    if z.dtype!=np.float32 or z.ndim!=1 or not 1<k<len(z)<=2**24 or not np.isfinite(z).all():
        raise ValueError("Ideal oracle requires finite raw FP32 logits")
    ids = np.argsort(-z,kind="stable")[:k]
    p,err,_ = r.certified_softmax(z)
    # For entries removed at a shift below -512, the actual probability is < 2^-700.
    lo = np.maximum(0.,np.nextafter(p[ids]*(1.-2*err)-2**-700,-np.inf))
    hi = np.minimum(1.,np.nextafter(p[ids]*(1.+2*err)+2**-700,np.inf))
    return Row(len(z),ids,lo,hi,float(hi[-1]),1.,1.)

