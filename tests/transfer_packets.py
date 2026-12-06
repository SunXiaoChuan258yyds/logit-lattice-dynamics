"""Check the physical packets, the two signed laws and the candidate-blind reader."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from paired_reference import PACK, SEEDS, layouts, normalized, read_row, write_row


def check(v):
    gen=np.random.default_rng(412)
    z=gen.normal(size=v).astype("f4")
    q=np.stack([z+gen.normal(scale=.3,size=v),z+gen.normal(scale=.3,size=v),z])
    qlog=normalized(q)
    data=write_row(z,7,99,anchor_z=z)
    assert data==write_row(z,7,99,anchor_z=z)
    for raw in data.values():
        assert len(raw)==SEEDS*PACK
    out,aux=read_row(data,qlog,anchor_z=z)
    one,_=read_row({k:b[:PACK] for k,b in data.items()},qlog,anchor_z=z)
    for k in one:
        assert np.allclose(one[k][0],out[k][0],atol=2e-14,rtol=0)
    assert aux["anchor"][0]==0
    assert np.array_equal(out["anchor"],np.broadcast_to(out["anchor_only"],(SEEDS,3)))
    for f in layouts(v).values():
        assert f.dtype.itemsize==PACK
    rr=layouts(v)["residual"].decode(data["residual"])
    # Read only the first six bytes of one stored head entry via its declared fields.
    head=(rr["loghead"][0].astype(np.uint32)<<16).view(np.float32)
    w=np.exp(head.astype(float))
    tail=max(-np.expm1(-1e-7),1-w.sum())/(v-256)
    a=np.full(v,tail); a[rr["ids"][0]]=w; a/=a.sum()
    p=np.exp(normalized(z))
    assert np.all((p-a)[rr["pos"]]>0)
    assert np.all((p-a)[rr["neg"]]<0)
    for j in range(3):
        zz=qlog[j]
        est=-np.dot(a,zz)+float(rr["t"][0])*(zz[rr["neg"][0]]-zz[rr["pos"][0]]).mean()
        assert abs(est-out["residual"][0,j])<1e-12
    p0=np.exp(normalized(z))
    k3=np.expm1(qlog-normalized(z))-(qlog-normalized(z))
    assert np.allclose(k3@p0,(normalized(z)-qlog)@p0,atol=1e-13)
    assert np.array_equal(data["iid"],write_row(z,7,99)["iid"])


if __name__=="__main__":
    check(384)
    check(65537)
    print("Passed uint16/uint32 roundtrip, signed sampling, zero-TV and k3 identities.")
