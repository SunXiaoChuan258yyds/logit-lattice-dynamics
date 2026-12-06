"""Bounds on realized forward KL from actual adjacent grid representatives."""
import numpy as np


def _exp_remainder(x):
    value = np.expm1(x)-x
    small = abs(x) < .001
    v = x[small]
    value[small] = v*v*(.5+v*(1/6+v*(1/24+v*(1/120+v/720))))
    return value


def _prefix_scores(delta, exponential, mean, remainder):
    """Use log(1+d)-d + E[exp(e)-1-e] for small d."""
    delta = np.atleast_1d(delta)
    near = abs(delta) < .25
    result = np.empty_like(delta)
    d = delta[near]
    log_remainder = np.log1p(d)-d
    tiny = abs(d) < .001
    v = d[tiny]
    log_remainder[tiny] = v*v*(-.5+v*(1/3+v*(-.25+v*(.2-v/6))))
    result[near] = log_remainder+np.atleast_1d(remainder)[near]
    result[~near] = np.log(np.atleast_1d(exponential)[~near])-np.atleast_1d(mean)[~near]
    return result


class CellProblem:
    def __init__(self, p, lower, upper):
        self.p = np.asarray(p,dtype=np.float64)
        self.lo = np.asarray(lower,dtype=np.float64)
        self.hi = np.asarray(upper,dtype=np.float64)
        if self.p.shape!=self.lo.shape or self.hi.shape!=self.p.shape or self.p.ndim!=1:
            raise ValueError("Expected one probability and one pair of endpoints per token")
        if not np.isfinite([self.p,self.lo,self.hi]).all() or np.any(self.p<0) or abs(self.p.sum()-1)>2e-14 or np.any(self.hi<self.lo):
            raise ValueError("Invalid probabilities or endpoints")
        self.shift = .5*self.lo.min()+.5*self.hi.max()
        self.left = self.lo-self.shift
        right = self.hi-self.shift
        if max(abs(self.left).max(),abs(right).max()) > 700:
            raise ValueError("The binary64 moment implementation requires endpoint span <= 1400.")
        w = self.hi-self.lo
        half = w/2
        mid = self.left+half
        small = half < .01
        sinhc_m1 = np.zeros_like(half)
        h2 = half[small]**2
        sinhc_m1[small] = h2*(1/6+h2*(1/120+h2*(1/5040+h2/362880)))
        sinhc_m1[~small] = np.sinh(half[~small])/half[~small]-1.
        self.ratio_m1 = np.expm1(mid) + np.exp(mid)*sinhc_m1
        self.ratio = np.exp(mid)*(1+sinhc_m1)
        self.cost = self.p*w
        self.gain = self.cost*self.ratio
        self.support = self.p>0
        self.anchor = int(np.argmax(self.p))
        self.h_left = _exp_remainder(self.left)
        self.h_gain = self.p*(_exp_remainder(right)-self.h_left)
        self.order = np.flatnonzero((w>0)&(self.p>0))
        # log(k)=mid+log(sinh(half)/half) retains order for both negative
        # shifts and slopes whose difference from one is below machine epsilon.
        log_ratio = mid+np.log1p(sinhc_m1)
        self.order = self.order[np.argsort(log_ratio[self.order],kind="stable")]
        self.base = float(self.p@np.expm1(self.left))
        self.exponential = float(self.p@np.exp(self.left))
        self.mean = float(self.p@self.left)
        self.remainder = float(self.p@self.h_left)

    def complete(self, known=None, error=None):
        """Minimum, attainable maximum witness, and upper bound. Binary64 arithmetic."""
        order = self.order
        base, exponential, mean, remainder = self.base, self.exponential, self.mean, self.remainder
        fixed_low = self.lo.copy()
        if known is not None:
            known=np.asarray(known,dtype=bool)
            error=np.asarray(error,dtype=float)
            if known.shape!=self.p.shape or error.shape!=self.p.shape:
                raise ValueError("Readback arrays must match the probability row")
            observed=error[known]
            if not np.isfinite(observed).all() or np.any((observed < self.lo[known]-1e-10)|(observed>self.hi[known]+1e-10)):
                raise ValueError("Readback outside declared uncertainty")
            fixed_low[known]=observed
            observed_centered=observed-self.shift
            delta=observed-self.lo[known]
            # Stable for close endpoints and safe for large positive differences.
            inc=np.exp(observed_centered)*(-np.expm1(-delta))
            exp_change=float(self.p[known]@inc)
            base+=exp_change
            exponential+=exp_change
            mean+=float(self.p[known]@delta)
            remainder+=float(self.p[known]@(_exp_remainder(observed_centered)-self.h_left[known]))
            order=order[~known[order]]
        def walk(indices):
            g=np.r_[0.,np.cumsum(self.gain[indices])]
            z=base+g
            exp_sum=exponential+g
            m=mean+np.r_[0.,np.cumsum(self.cost[indices])]
            h=remainder+np.r_[0.,np.cumsum(self.h_gain[indices])]
            return z,exp_sum,m,h,_prefix_scores(z,exp_sum,m,h)

        def rescore(indices, count):
            e=fixed_low.copy()
            raised=indices[:count]
            e[raised]=self.hi[raised]
            e-=e[self.anchor]
            e-=self.p@e
            if e.max() < 700:
                return float(np.log1p(self.p@_exp_remainder(e)))
            largest=e[self.p>0].max()
            return float(largest+np.log(self.p@np.exp(np.minimum(e-largest,0.))))

        lows=walk(order)[-1]
        minimum=rescore(order,int(lows.argmin()))
        fixed_high=self.hi if known is None else np.where(known,fixed_low,self.hi)
        if minimum>0:
            for common in (fixed_low[self.anchor],fixed_high[self.anchor]):
                if np.all(~self.support|(fixed_low==common)|(fixed_high==common)):
                    minimum=0.
                    break
        reverse=order[::-1]
        z,exp_sum,m,h,highs=walk(reverse)
        vertex=rescore(reverse,int(highs.argmax()))
        upper = vertex
        target=self.ratio_m1[reverse]
        near=abs(target)<.25
        crossing = np.flatnonzero(np.where(near,z[1:]>=target,exp_sum[1:]>=self.ratio[reverse]))
        if len(crossing):
            j=int(crossing[0])
            idx=reverse[j]
            if self.gain[idx]>0:
                gap=target[j]-z[j] if near[j] else self.ratio[idx]-exp_sum[j]
                fraction=np.clip(gap/self.gain[idx],0.,1.)
                increment=fraction*self.gain[idx]
                value=_prefix_scores(z[j]+increment,exp_sum[j]+increment,
                                     m[j]+fraction*self.cost[idx],h[j]+fraction*self.h_gain[idx])
                upper=max(upper,float(value[0]))
        return minimum,vertex,upper


def cell_bounds(p,lower,upper,known_mask=None,error=None):
    return CellProblem(p,lower,upper).complete(known_mask,error)


class SharedPhase:
    def __init__(self,p,lo,hi,r):
        p,lo,hi,r=map(lambda x:np.asarray(x,dtype=float),(p,lo,hi,r))
        lo=np.where(r==1,hi,lo)
        choices=np.flatnonzero((hi>lo)&(r>0)&(r<1))
        cuts, ranks = np.unique(1-r[choices],return_inverse=True)
        self.k = len(p)
        self.rank = np.zeros(len(p),dtype=int)
        self.rank[choices]=ranks+1
        self.tokens=choices[np.argsort(ranks,kind="stable")]
        self.first=np.r_[0,np.cumsum(np.bincount(ranks,minlength=len(cuts)))]
        self.cuts=cuts
        gains=p[choices]*np.exp(lo[choices])*np.expm1(hi[choices]-lo[choices])
        costs=p[choices]*(hi[choices]-lo[choices])
        z=p@np.expm1(lo)+np.r_[0.,np.cumsum(np.bincount(ranks,weights=gains,minlength=len(cuts)))]
        m=p@lo+np.r_[0.,np.cumsum(np.bincount(ranks,weights=costs,minlength=len(cuts)))]
        self.losses=np.log1p(z)-m
        self.average=float(np.diff(np.r_[0.,cuts,1.])@self.losses)

    def audit(self, budget, read_bits, guard=1e-10, by_runs=False):
        low,high=0,len(self.cuts)
        n=0
        if by_runs:
            verdict=np.where(self.losses+guard<=budget,1,
                             np.where(self.losses-guard>budget,-1,0))
            starts=np.r_[0,np.flatnonzero(verdict[1:]!=verdict[:-1])+1]
        while True:
            vals=self.losses[low:high+1]
            a,b=float(vals.min()),float(vals.max())
            if b+guard<=budget: return n,"accept",a,b
            if a-guard>budget: return n,"reject",a,b
            if low==high: return n,"tie",a,b
            if by_runs:
                first,last=np.searchsorted(starts,[low,high],side="right")-1
                if first==last: return n,"tie",a,b
                mid=starts[(first+last+1)//2]
            else:
                mid=(low+high+1)//2
            token=self.tokens[self.first[mid-1]]
            group=int(token)//64
            ranks=self.rank[group*64:(group+1)*64]
            bits=read_bits(group)
            successes=ranks[(ranks>0)&bits]
            failures=ranks[(ranks>0)&~bits]
            if len(successes): low=max(low,int(successes.max()))
            if len(failures): high=min(high,int(failures.min())-1)
            if low>high: raise ValueError("Stored code violates its declared common phase")
            n+=1
