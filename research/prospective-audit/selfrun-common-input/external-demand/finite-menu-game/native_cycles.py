"""Execute shared rank-two logit constructions on the pinned b13032 writer and scorer."""
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
ROOT=next(r for r in HERE.parents if (r/"experiments/rank_native_api.py").exists())
sys.path.insert(0,str(STUDY/"native-sufficiency"))
from native_oracle import SOURCE,ZIG,compiled_oracle
sys.path.insert(0,str(ROOT/"research/prospective-audit/native/orbits"))
from check_cpp_writer import compiled_writer


def mean_parameter(W, desired):
    z=np.zeros(2)
    for iteration in range(30):
        logits=W@z
        p=np.exp(logits-logits.max())
        p/=p.sum()
        mean=p@W
        if np.linalg.norm(mean-desired)<1e-14:
            return z,iteration
        centered=W-mean
        cov=centered.T@(p[:,None]*centered)
        z-=np.linalg.solve(cov,mean-desired)
    raise ArithmeticError("The polygon moment did not converge")


def run_case(h,repeats,write,oracle):
    gamma=1e-4
    ix=np.arange(h)
    head=np.stack((np.cos(2*np.pi*ix/h),np.sin(2*np.pi*ix/h)),axis=1)
    step=(h-1)//2
    normal=(head[step]-head[0])/np.linalg.norm(head[step]-head[0])
    projections=head@normal
    ordered=sorted((b-a for b in projections for a in projections),reverse=True)
    alpha=0.25
    radius=2*gamma/(alpha*(ordered[0]+ordered[1]))
    candidate_parameters=radius*head
    candidate_rows=np.tile((candidate_parameters@head.T).astype("<f4"),(1,repeats))
    teachers=[]
    native_matrix=[]
    max_mean_error=0.
    for i in range(h):
        j=(i+step)%h
        direction=head[j]-head[i]
        desired=alpha*direction/np.linalg.norm(direction)
        z,niter=mean_parameter(head,desired)
        logits=(head@z).astype("<f4")
        p=np.exp(logits.astype(float));p/=p.sum()
        max_mean_error=max(max_mean_error,np.linalg.norm(p@head-desired))
        words=write(np.tile(logits,repeats))
        teachers.append(dict(edge=[i,j],z=z.tolist(),newton_iterations=niter,
                             word_sha256=hashlib.sha256(words.tobytes()).hexdigest()))
        native_matrix.append([float(oracle.score(candidate,words,0)["kld"]) for candidate in candidate_rows])
    scale=Fraction(1,10000)
    arrows=[]
    edge_lower=[]
    other_upper=[]
    for i,row in enumerate(native_matrix):
        expected=(i,(i+step)%h)
        diffs={(a,b):Fraction(row[a])-Fraction(row[b]) for a in range(h) for b in range(h) if a!=b}
        strong=[e for e,v in diffs.items() if v>scale]
        edge_lower.append(float(diffs[expected]))
        other_upper.append(float(max(v for e,v in diffs.items() if e!=expected)))
        arrows.append(strong)
    actual_pass=all(e==[(i,(i+step)%h)] for i,e in enumerate(arrows))
    masks=[]
    for mask in range(1,1<<h):
        opts=[i for i in range(h) if (mask>>i)&1]
        possible=[a for a in opts if all(Fraction(row[a])-min(Fraction(row[b]) for b in opts)<=scale for row in native_matrix)]
        if not possible:masks.append(mask)
    return dict(h=h,repeated_tokens=repeats,vocabulary=h*repeats,gamma="1/10000",head_rank=2,
                radius=radius,mean_radius=alpha,after_fp32_max_mean_error=max_mean_error,
                teachers=teachers,candidate_parameters=candidate_parameters.tolist(),candidate_rows_sha256=hashlib.sha256(candidate_rows.tobytes()).hexdigest(),
                KLD_binary64_hex=[[x.hex() for x in row] for row in native_matrix],
                min_targeted_gap=min(edge_lower),max_other_gap=max(other_upper),
                actual_arrows=arrows,exactly_designated_arrows=actual_pass,failed_masks=masks,
                full_only=masks==[(1<<h)-1])


def main():
    with compiled_writer(SOURCE,ZIG) as (write,writer), compiled_oracle() as oracle:
        cases=[run_case(h,n,write,oracle) for h,n in ((3,1),(5,1),(7,1),(5,49664))]
        obj=dict(writer=writer,scorer=oracle.metadata,cases=cases)
    path=HERE/"native-cycles.json"
    blob=(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    if path.exists():assert path.read_bytes()==blob
    else:path.write_bytes(blob)
    for c in cases:
        print(c["h"],c["vocabulary"],c["full_only"],c["min_targeted_gap"],c["max_other_gap"])


if __name__=="__main__":
    main()
