"""Additional physical permutations in directions suggested by missed Qwen rankings."""
import argparse
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

import physical
import mixed

HERE=Path(__file__).resolve().parent


def directions(width):
    from scipy.optimize import linprog
    from scipy.sparse import eye,hstack,kron,csr_matrix
    info,_,a=mixed.load(width)
    n,k,m,_=a.shape
    orders=list(itertools.permutations(range(m)))
    base=json.loads((HERE/f"qwen-prefix-{width}-mixed.json").read_bytes())
    known={tuple(info["names"].index(t) for t in rec["order"]) for rec in base["orders"]}
    aeq=hstack((kron(eye(n),np.ones((1,k))),csr_matrix((n,1))),format="csr")
    candidates=[]
    for order in orders:
        if order in known:
            continue
        gaps=a[:,:,order[1:],0]-a[:,:,order[:-1],1]
        aub=np.column_stack((-gaps.reshape(n*k,m-1).T,np.ones(m-1)))
        sol=linprog(np.r_[np.zeros(n*k),-1.],A_ub=aub,b_ub=np.zeros(m-1),A_eq=aeq,b_eq=np.ones(n),
                    bounds=[(0,None)]*(n*k)+[(None,None)],method="highs")
        assert sol.success
        weights=-sol.ineqlin.marginals
        coeff=np.zeros(m)
        for (u,v),w in zip(zip(order,order[1:]),weights):
            coeff[u]-=w
            coeff[v]+=w
        # Pure file-pair directions already have certified endpoint rows.
        if np.count_nonzero(abs(coeff)>.005)<3:
            continue
        coeff/=sum(abs(coeff))
        candidates.append((-sol.fun,coeff))
    selected=[]
    for _,v in sorted(candidates,key=lambda x:-x[0]):
        if all(np.linalg.norm(w-v)>.15 for w in selected):
            selected.append(v)
    return np.asarray(selected[:32])


def capture(base, width, coeffs):
    archive=physical.read(physical.NATIVE/"orbits/evidence/qwen-stress.json")
    hashes=archive["inputs"]
    names=sorted(hashes["candidate_npy"])
    arr={}
    for name,expected in {"teacher":hashes["teacher_npy"],**hashes["candidate_npy"]}.items():
        f=base/"qwen-stress/capture"/(name+".npy")
        assert physical.sha(f)==expected
        arr[name]=np.load(f,mmap_mode="r",allow_pickle=False)
    zrows=arr.pop("teacher")
    n,v=zrows.shape
    raw=physical.paid_rows(base,width,hashes,(n,v))
    evidence=[{"coefficients":list(cs),"rows":[]} for cs in coeffs]
    for i,z in enumerate(zrows):
        assert float(z.max())-float(z.min())<511
        p,rel,_=physical.certified_softmax(z)
        orderz=np.argsort(z,kind="stable")
        zs,ps=z[orderz],p[orderz]
        high=raw[i,8:].view("<u2")>>(16-width)
        logits=[np.asarray(arr[name][i],dtype=float) for name in names]
        assert max(np.abs(x).max() for x in logits)<512
        parts=[physical.certified_softmax(x)[2] for x in logits]
        ds=[logits[0]-x for x in logits]
        for rec in evidence:
            # Sort by the proposed linear utility. Only an explicit successful
            # byte comparison licenses a physical witness; optimality is unused.
            proj=sum(t*d for t,d in zip(rec["coefficients"],ds))
            idx=np.lexsort((proj,high))
            alt=np.empty_like(z)
            alt[idx]=zs
            encoded=physical.encode_source_row(alt)
            matched=(encoded[:8]==raw[i,:8].tobytes() and
                     np.array_equal(np.frombuffer(encoded,"<u2",offset=8,count=v)>>(16-width),high))
            if matched:
                ww=np.empty_like(p)
                ww[idx]=ps
            else:
                alt,ww=z,p
            scores=[]
            for j,d in enumerate(ds):
                value=physical.pair_sum(ww*d)
                error=2*rel*(float(abs(d).max())+1)+2**-37
                scores.append([math.nextafter(value+(parts[j][0]-parts[0][1])-error,-math.inf),
                               math.nextafter(value+(parts[j][1]-parts[0][0])+error,math.inf)] if j else [0.,0.])
            rec["rows"].append([int(matched),hashlib.sha256(alt.tobytes()).hexdigest(),scores])
    return {"width":width,"names":names,"prefix_sha256":hashes["prefixes"][str(width)],"directions":evidence}


def inputs(width):
    info,options,a=mixed.load(width)
    path=HERE/f"qwen-prefix-{width}-extra.json.gz"
    obj=json.loads(gzip.decompress(path.read_bytes()))
    assert obj["names"]==info["names"] and obj["prefix_sha256"]==info["prefix_sha256"]
    extra=np.asarray([[r[2] for r in x["rows"]] for x in obj["directions"]]).transpose(1,0,2,3)
    return info,options+[f"extra-{j}" for j in range(len(extra[0]))],np.concatenate((a,extra),axis=1)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root",type=Path)
    ap.add_argument("--score",action="store_true")
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    width=4
    path=HERE/f"qwen-prefix-{width}-extra.json.gz"
    if args.raw_root:
        if args.write:
            cs=directions(width)
        else:
            cs=[r["coefficients"] for r in json.loads(gzip.decompress(path.read_bytes()))["directions"]]
        print(len(cs),"directions",flush=True)
        result=capture(args.raw_root,width,cs)
        if args.write:
            path.write_bytes(gzip.compress(json.dumps(result,separators=(",",":")).encode("ascii"),mtime=0))
        else:
            assert result==json.loads(gzip.decompress(path.read_bytes()))
    if args.score or not args.raw_root:
        # Reuse the rank search and exact verifier on an augmented per-row menu.
        info,options,lohi=inputs(width)
        info={**info,"rows_gz_sha256":hashlib.sha256(
            bytes.fromhex(info["rows_gz_sha256"])+bytes.fromhex(physical.sha(path))).hexdigest()}
        source=info,options,lohi
        out=HERE/"qwen-prefix-4-extended-orders.json"
        if args.write:
            obj=mixed.make(width,True,source)
            out.write_text(json.dumps(obj,separators=(",",":"))+"\n",encoding="utf-8")
        mixed.verify(json.loads(out.read_bytes()),source)


if __name__=="__main__":
    main()

