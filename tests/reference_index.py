"""Enumerate finite shared-phase cells and check their reference-only U4 reader."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from advice_panel import compile_index,verdict
from advice_reader import decide
from cell_readback import SharedPhase
from midpoint_check import check
from phase_read import pack


def main():
    rng=np.random.default_rng(8771)
    checked=0
    for n in (1,2,7,64,65,131):
        for _ in range(8):
            frac=rng.integers(0,9,n)/9
            p=rng.random(n)+.05
            p/=p.sum()
            width=np.exp(rng.uniform(-5,.5,n))
            low_code=rng.integers(0,15,n,dtype=np.uint8)
            lo=-frac*width
            hi=lo+np.where(frac>0,width,0)
            s=SharedPhase(p,lo,hi,frac)
            check(p,lo,hi)
            for budget in (0.,.002,.01,.03,float(s.losses[0]),float(np.median(s.losses))):
                index,_=compile_index(s,low_code,budget)
                nrun=(len(index)-1)//3+1
                bounds=np.r_[0.,s.cuts,1.]
                for a,b in zip(bounds[:-1],bounds[1:],strict=True):
                    u=(a+b)/2
                    high=u>=1-frac
                    codes=low_code+high.astype(np.uint8)
                    raw=pack(codes)
                    observed=[]
                    def fetch(g):
                        observed.append(g)
                        return raw[32*g:32*(g+1)]
                    e=np.where(high,hi,lo)
                    label=int(verdict(np.log1p(p@np.expm1(e))-p@e,budget))
                    assert decide(index,n,fetch)==label
                    assert len(observed) <= (nrun-1).bit_length()
                    checked+=1
    print(f"{checked} physical state/budget decisions checked, including guarded equalities.")


if __name__=="__main__":
    main()
