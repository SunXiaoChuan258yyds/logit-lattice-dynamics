"""Certify entire oscillation balls within the measured pure-record cell."""
from decimal import Decimal, localcontext
from basis import RAW,WIT,arrays,np,read,save,source,verifier
from tail_moment import head,paid_rows,up
from qeval_bounds import prepare_pair
import math

def exp_upper(radius):
    with localcontext() as ctx:
        ctx.prec=60
        exact=Decimal.from_float(float(radius)).exp().next_plus()
        return float(up(float(exact)))

class ConditionalTail:
    def __init__(self,row,d,pl,ph,off):
        self.row=row;self.d=d;self.off=off
        ix=np.flatnonzero(row["mask"])
        ix=ix[np.argsort(-d[ix])]
        p=(pl[ix]+ph[ix])*.5
        assert np.all(p>0) and np.max((ph[ix]-pl[ix])/p)<2.**-34
        self.ds=-d[ix];self.scale=max(1.,float(np.max(abs(self.ds))))
        self.ps=np.r_[0.,np.cumsum(p)]
        self.ms=np.r_[0.,np.cumsum(p*d[ix])]
        self.p=self.ps[-1];self.m=self.ms[-1]
        self.p_lower=self.p*(1-2.**-32)

    def upper(self,radius):
        ratio=exp_upper(radius)
        k=ratio-1.
        lo,hi=-self.ds[-1],-self.ds[0]
        for _ in range(32):
            t=(lo+hi)*.5
            n=int(np.searchsorted(self.ds,-t))
            residual=self.m-t*self.p+k*(self.ms[n]-t*self.ps[n])
            if residual>=0:lo=t
            else:hi=t
        t=(lo+hi)*.5
        n=int(np.searchsorted(self.ds,-t))
        residual=self.m-t*self.p+k*(self.ms[n]-t*self.ps[n])
        # Each prefix sum has <2^16 terms; this covers its absolute rounding
        # error, the certified source midpoint error, and signed subtractions.
        guard=(self.p+k*self.ps[n])*max(self.scale,abs(t))*2.**-30
        mu=min(-self.ds[0], float(up(t+up(max(0.,float(up(residual+guard)))/self.p_lower))))
        return float(up(head(self.row,self.d,mu)+self.off))

def run():
    h,source_logits=source();h=h[12:].astype(float);source_logits=source_logits[12:]
    hn=np.sqrt(np.sum(h*h,axis=1))*(1+2.**-40)
    m,_,_=arrays()
    table=verifier.weight_table()
    p=[verifier.probabilities(z.astype(float),table)[:2] for z in source_logits]
    parts={k:[verifier.probabilities(z.astype(float),table)[2:] for z in mat] for k,mat in m.items() if k!="teacher"}
    record=read(WIT/"verified.json")
    rows=paid_rows("avx2")
    needed=sorted({(g["worlds"]["source"][0],b) for menu,g in record["menus"].items() for b in menu.split("/") if b!=g["worlds"]["source"][0]})
    swaps=read(RAW/"scale.json")
    out={}
    for a,b in needed:
        objects=[]
        for i,row in enumerate(rows):
            c=prepare_pair(m[a][i],m[b][i],parts[a][i],parts[b][i])
            objects.append(ConditionalTail(row,c.d,*p[i],c.offset[1]))
        def total(radii):
            return float(verifier.mean_bounds([[0.,o.upper(r)] for o,r in zip(objects,radii)])[1])
        def radii(t,mode):
            if mode=="oscillation":return [t]*12
            # Bounds for an exact real linear residual followed by binary32 round-to-nearest.
            mag=np.max(abs(source_logits.astype(float)),axis=1)+hn*t
            return up(up(math.sqrt(2)*(1.+2.**-45)*hn*t)+2.**-22*mag+1e-40)
        def boundary(mode,gamma):
            top=16. if mode=="oscillation" else .07
            if total(radii(0,mode))>gamma:return {"certified":None}
            if total(radii(top,mode))<=gamma:return dict(certified=top,screen_failure=None,upper_at_certified=total(radii(top,mode)))
            lo,hi=0.,top
            for _ in range(24):
                t=(lo+hi)/2
                if total(radii(t,mode))<=gamma:lo=t
                else:hi=t
            return dict(certified=lo,screen_failure=hi,upper_at_certified=total(radii(lo,mode)))
        out[a+"/"+b]=dict(boundary={mode:{str(g):boundary(mode,g) for g in (0.,.0001)} for mode in ("oscillation","frobenius")},
            zero=total([0.]*12),swaps={k:total(rec["per_row_oscillation"]) for k,rec in swaps.items()})
        print(a,b,out[a+"/"+b]["boundary"]["oscillation"],flush=True)
    save(RAW/"trust.json",dict(directed=out,hidden_norms=list(hn),menus={menu:dict(source=g["worlds"]["source"][0],
        pairs=[g["worlds"]["source"][0]+"/"+b for b in menu.split("/") if b!=g["worlds"]["source"][0]]) for menu,g in record["menus"].items()}))

if __name__=="__main__":run()
