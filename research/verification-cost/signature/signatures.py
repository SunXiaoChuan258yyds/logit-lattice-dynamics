"""Count unresolved vocabulary relabelings after a complete case is revealed."""
import argparse
import hashlib
import json
from pathlib import Path
from itertools import combinations,permutations

import numpy as np

def counts(x):
    contiguous=np.ascontiguousarray(x)
    records=contiguous.view(np.dtype((np.void,contiguous.shape[1]*4))).ravel()
    _,ns=np.unique(records,return_counts=True)
    extras=ns[ns>1]
    return dict(ambiguous_channels=int(extras.sum()),largest_block=int(ns.max()),pairs=int(np.dot(ns,ns-1))//2)

def compute(src):
    metadata=json.loads((src/"teacher-receipt.json").read_bytes())
    records=metadata["receipts"]
    layers=[];case=[]
    for r in records:
        spec=r["spec"]
        p=src/spec["npy"]
        if hashlib.sha256(p.read_bytes()).hexdigest()!=r["npy_sha256"]:
            raise ValueError(p)
        row=np.load(p,allow_pickle=False).ravel()[:248070]
        if row.dtype!=np.dtype("<f4") or len(row)!=248070:
            raise ValueError("Unexpected raw row")
        layers.append(row)
        case.append(spec["case"])
    rows=np.stack(layers)
    return panel(rows,case)


def compute_gum(source,manifest):
    ids=[r["id"] for r in json.loads((manifest/"panel.json").read_bytes())["selected"]]
    array=source/"control.npy"
    if hashlib.sha256(array.read_bytes()).hexdigest()!=json.loads((manifest/"control.json").read_bytes())["sha256"]:
        raise ValueError("GUM control FP32 output checksum")
    rows=np.load(array,allow_pickle=False)[:,:248070]
    if rows.shape!=(24,248070) or rows.dtype!=np.dtype("<f4") or len(set(ids))!=24:
        raise ValueError("Unexpected GUM control capture")
    return panel(rows,ids)


def panel(rows,case):
    cutoff=np.partition(rows,-512,axis=1)[:,-512]
    allowed=np.all(rows<cutoff[:,None],axis=0)
    template=np.ascontiguousarray(rows[:,allowed].T.view(np.uint32))
    case_order=list(dict.fromkeys(case))
    group_indices=[np.flatnonzero(np.asarray(case)==c) for c in case_order]
    full=counts(template)
    single={c:counts(template[:,ids]) for c,ids in zip(case_order,group_indices)}
    # Re-read only colliding signatures when two cases are combined.
    pairs={}
    for i,ids in enumerate(group_indices):
        block=np.ascontiguousarray(template[:,ids]).view(np.dtype((np.void,len(ids)*4))).ravel()
        _,inv,ns=np.unique(block,return_inverse=True,return_counts=True)
        active=ns[inv]>1
        for j in range(i+1,len(group_indices)):
            if np.any(active):
                combined=counts(template[active][:,np.concatenate((ids,group_indices[j]))])
            else:
                combined=dict(ambiguous_channels=0,largest_block=1,pairs=0)
            pairs[case_order[i]+" / "+case_order[j]]=combined
    return dict(vocabulary=rows.shape[1],rows=rows.shape[0],cases=len(case_order),movable_channels=int(allowed.sum()),full=full,one_case=single,two_cases=pairs)

def check():
    x=np.array([[0,0,2,4],[2,0,3,1],[0,4,2,4]],dtype=np.uint32)
    p=np.array([[.2,.1,.3,.4],[.3,.1,.4,.2],[.3,.2,.1,.4]])
    d=np.arange(12).reshape(3,4)**2
    c=(p.T@d)/3
    for k in range(4):
        for S in combinations(range(3),k):
            groups={}
            for j in range(4):
                groups.setdefault(tuple(x[list(S),j]),[]).append(j)
            optimum=sum(max(sum(c[u,v] for u,v in zip(g,a)) for a in permutations(g)) for g in groups.values())
            brute=max(sum(c[u,v] for u,v in enumerate(a)) for a in permutations(range(4)) if np.array_equal(x[list(S),:][:,a],x[list(S),:]))
            assert abs(optimum-brute)<1e-11

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path("build/q35-market"))
    p.add_argument("--gum",type=Path,help="GUM capture root for the retrospective replication")
    p.add_argument("--manifest",type=Path,default=Path("results/market-corpus"))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    check()
    results=compute_gum(a.gum,a.manifest) if a.gum else compute(a.source)
    a.out.write_bytes((json.dumps(results,indent=2)+"\n").encode())
    print(results["movable_channels"],results["full"],{k:v["pairs"] for k,v in results["one_case"].items()})
