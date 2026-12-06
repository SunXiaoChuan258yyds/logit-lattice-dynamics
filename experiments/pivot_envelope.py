"""Check all one-coordinate conditional Jensen bounds with one probability sort."""
import numpy as np

from dependence_envelope import conditional_bounds


def all_pivots(base, w, r):
    w, r = np.asarray(w,float), np.asarray(r,float)
    base = float(base + w[r == 1].sum())
    keep = (w>0) & (r>0) & (r<1)
    w, r = w[keep], r[keep]
    if len(r)==0:
        val = float(np.log(base))
        return dict(upper=val,witness=val,pivot_weight_rank=0)
    order = np.argsort(r,kind="stable")
    w, r = w[order], r[order]
    complement = 1-r
    cuts = np.searchsorted(r,complement,side="right")
    weighted = np.r_[0.,np.cumsum(w*r)]
    tail = np.r_[np.cumsum(w[::-1])[::-1],0.]
    expected_increment = float(np.dot(w,r))
    high = weighted[cuts] + complement*tail[cuts] - w*np.minimum(r,complement)
    t = np.clip(high,0.,complement*expected_increment)
    scores = complement*np.log(base+t/complement)+r*np.log(base+(expected_increment-t)/r)
    pivot = int(np.argmin(scores))
    rank = int(1+np.sum(w>w[pivot]))
    others = np.flatnonzero(np.arange(len(w))!=pivot)
    ix = np.r_[pivot,others[np.argsort(-w[others],kind="stable")]]
    checked,witness = conditional_bounds(base,w[ix],r[ix])
    if abs(checked-scores[pivot]) > 2e-10:
        raise ArithmeticError("Pivot scan and direct conditional calculation disagree")
    return dict(upper=float(checked),witness=float(witness),pivot_weight_rank=rank)
