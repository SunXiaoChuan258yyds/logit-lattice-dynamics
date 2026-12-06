"""Forward KL over a Cartesian product of finite joint error supports."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class BlockBounds:
    minimum: float
    feasible_maximum: float
    upper_bound: float
    argmin: tuple
    argmax: tuple
    split_block: int | None
    edge_gap: float


def phase_block_support(p_block, lower_block, upper_block, fraction_block):
    """Moment pairs (sum p*error, sum p*exp(error)) in increasing phase order.

    The probabilities are the full row's weights restricted to this block.
    A fraction of zero fixes the lower endpoint, and one fixes the upper.
    Fractions tied within the block change state together.
    """
    p,lo,hi,r=(np.asarray(a,dtype=float) for a in
               (p_block,lower_block,upper_block,fraction_block))
    if not (p.ndim==1 and p.shape==lo.shape==hi.shape==r.shape and p.size):
        raise ValueError("Supply four equally sized, nonempty vectors.")
    if not all(np.isfinite(a).all() for a in (p,lo,hi,r)):
        raise ValueError("Nonfinite block data.")
    if np.any(p<0) or np.any(hi<lo) or np.any((r<0)|(r>1)):
        raise ValueError("Invalid probability, error interval, or rounding fraction.")
    e=np.where(r==1,hi,lo)
    order=np.flatnonzero((r>0)&(r<1)&(hi>lo))
    order=order[np.argsort(-r[order],kind="stable")]
    with np.errstate(over="raise",invalid="raise"):
        x=float(p@e)
        y=float(p@np.exp(e))
        if not len(order):
            return np.array([[x,y]])
        width=hi[order]-lo[order]
        dx=p[order]*width
        dy=p[order]*np.exp(hi[order])*(-np.expm1(-width))
        ends=np.r_[r[order[:-1]]!=r[order[1:]],True]
        return np.column_stack((np.r_[x,x+np.cumsum(dx)[ends]],
                                np.r_[y,y+np.cumsum(dy)[ends]]))


def _chain(points,upper):
    # At fixed x retain the appropriate extremal ordinate. Keep original indices.
    indices=sorted(range(len(points)),key=lambda i:(points[i,0],-points[i,1] if upper else points[i,1],i))
    chain=[]
    for index in indices:
        x,y=points[index]
        if chain and x==points[chain[-1],0]:
            continue
        while len(chain)>=2:
            ax,ay=points[chain[-2]]
            bx,by=points[chain[-1]]
            cross=(bx-ax)*(y-by)-(by-ay)*(x-bx)
            if (cross<0 if upper else cross>0):
                break
            chain.pop()
        chain.append(index)
    return chain


def _boundary(supports,upper):
    initial=[]
    edges=[]
    for block,points in enumerate(supports):
        chain=_chain(points,upper)
        initial.append(chain[0])
        for a,b in zip(chain,chain[1:]):
            dx,dy=points[b]-points[a]
            edges.append((dy/dx,block,b,dx,dy))
    # Stable sorting preserves the internal order of each block.
    edges.sort(key=lambda edge:edge[0],reverse=upper)
    return initial,edges


def _point(supports,state):
    return tuple(math.fsum(s[i,j] for s,i in zip(supports,state)) for j in (0,1))


def _state(initial,edges,count):
    result=initial.copy()
    for _,block,i,_,_ in edges[:count]:
        result[block]=i
    return result


def block_bounds(supports):
    """Audit moment supports; witnesses index a legal state in each input array.

    Each block supplies a nonempty array of (linear, exponential) moments.
    Replace a fully observed block with its single observed point. edge_gap
    is the analytic width-squared/8 guarantee for a fractional edge.
    Binary64 evaluation assumes representable moments and their sums.
    """
    supports=[np.asarray(s,dtype=float) for s in supports]
    if not supports or any(s.ndim!=2 or s.shape[1]!=2 or not len(s) for s in supports):
        raise ValueError("Supply a nonempty two-column support for every block.")
    if any(not np.isfinite(s).all() or np.min(s[:,1])<0 for s in supports):
        raise ValueError("Moments must be finite with nonnegative exponential component.")
    if math.fsum(np.min(s[:,1]) for s in supports)<=0:
        raise ValueError("The total exponential moment must be positive at every state.")

    def scan(upper):
        start,edges=_boundary(supports,upper)
        x,y=_point(supports,start)
        best=math.log(y)-x
        count=0
        interior=None
        for j,(slope,block,_,dx,dy) in enumerate(edges):
            if upper and y<slope<y+dy:
                interior=(j,block,slope,dx)
            x+=dx
            y+=dy
            value=math.log(y)-x
            if (value>best if upper else value<best):
                best,count=value,j+1
        state=_state(start,edges,count)
        x,y=_point(supports,state)
        return math.log(y)-x,state,start,edges,interior

    minimum,amin,_,_,_=scan(False)
    witness,amax,start,edges,interior=scan(True)
    bound=witness
    split=None
    gap=0.
    if interior is not None:
        j,split,slope,dx=interior
        state=_state(start,edges,j)
        x,y=_point(supports,state)
        bound=max(bound,math.log(slope)-x-(slope-y)/slope)
        gap=dx*dx/8.
        # Every state of the split block may improve upon its hull endpoints.
        others_x=math.fsum(s[i,0] for b,(s,i) in enumerate(zip(supports,state)) if b!=split)
        others_y=math.fsum(s[i,1] for b,(s,i) in enumerate(zip(supports,state)) if b!=split)
        points=supports[split]
        values=np.log(others_y+points[:,1])-others_x-points[:,0]
        i=int(np.argmax(values))
        if values[i]>witness:
            state[split]=i
            amax=state
            x,y=_point(supports,amax)
            witness=math.log(y)-x
            bound=max(bound,witness)
    return BlockBounds(minimum,witness,bound,tuple(amin),tuple(amax),split,gap)
