"""Independent rational panel and single-panel byte/precision audit of exact-permutation witnesses."""
import argparse
import hashlib
import io
import itertools
import json
import math
from decimal import Decimal, localcontext
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[2].parent
QHASH="00896ec22cc74f90974b049dfd50fd69ccd371ed8c0833472cfe5232b9438f01"


def sha(b):return hashlib.sha256(b).hexdigest()


def exact(cases,summary):
    failures=[];world_excess=[];lottery_worst_margin=[]
    for key,case in cases.items():
        control=summary[key];rows=case["rows"]
        n=len(case["names"]);worlds=[]
        for j in range(6):
            lo=[sum(F(r["worlds"][j]["costs"][a][0]) for r in rows)/len(rows) for a in range(n)]
            hi=[sum(F(r["worlds"][j]["costs"][a][1]) for r in rows)/len(rows) for a in range(n)]
            world=[max(F(0),v-min(hi)) for v in lo]
            worlds.append(world)
            world_excess+= [F(control["per_world_regret_lower"][j][a])-world[a] for a in range(n)]
        det=min(max(w[a] for w in worlds) for a in range(n))
        if F(control["deterministic_lower"])>det:failures.append((key,"det"))
        prior=control["lottery_prior"]
        if prior:
            ids,weights=prior["indices"],prior["weights32"]
            assert sum(weights)==32 and min(weights)>=0 and len(set(ids))==3
            val=min(sum(F(w,32)*worlds[i][a] for i,w in zip(ids,weights)) for a in range(n))
            lottery_worst_margin.append(val-F(control["lottery_lower"]))
            if F(control["lottery_lower"])>val:failures.append((key,"lottery"))
        else:assert control["lottery_lower"]==0
    return {"panels":len(cases),"world_cost_checks":len(world_excess),
            "overstated_world_components":sum(x>0 for x in world_excess),"max_component_overstatement":float(max(world_excess)),
            "failed_summary_bounds":failures,"min_prior_headroom":float(min(lottery_worst_margin))}


def exp_weights(z):
    # Ranges fixed by this corpus guard. Grid exponentials use 80 decimal digits.
    x=z.astype(float);peak=float(max(x));y=x-peak
    assert np.max(np.abs(x))<=128 and min(y)>=-128
    k=np.rint(16*y).astype(np.int32)
    r=y-k/16
    assert np.max(np.abs(r))<=.0312500000001
    p=np.ones_like(r)
    for j in range(12,0,-1):p=1+r*p/j
    w=TABLE[k+2048]*p
    total=math.fsum(w)
    with localcontext() as ctx:
        ctx.prec=80
        logz=float(Decimal.from_float(peak)+Decimal.from_float(total).ln())
    return w/total,logz


def normalized_game(data):
    worst_margin=None
    positive=0
    for name,case in data["cases"].items():
        n=len(case["names"]);rows=case["rows"];m=len(rows)
        assert m>0 and len({q["id"] for q in rows})==m
        pairs=list(itertools.permutations(range(n),2));regs=[]
        for j,pair in enumerate(pairs):
            ws=[q["worlds"][j] for q in rows]
            assert all(tuple(w["pair"])==pair and len(w["costs"])==n for w in ws)
            L=[sum(F(w["costs"][i][0]) for w in ws)/m for i in range(n)]
            U=[sum(F(w["costs"][i][1]) for w in ws)/m for i in range(n)]
            regs.append([max(F(0),x-min(U)) for x in L])
        summary=data["summary"][name];mu=summary["prior4096"]
        assert len(mu)==len(pairs) and sum(mu)==4096 and all(type(t) is int and t>=0 for t in mu)
        best=min(max(row[a] for row in regs) for a in range(n))
        prior=min(sum(F(t,4096)*row[a] for t,row in zip(mu,regs)) for a in range(n))
        gap=min(best-F(summary["deterministic_lower"]),prior-F(summary["lottery_lower"]))
        assert gap>=0
        worst_margin=gap if worst_margin is None else min(worst_margin,gap)
        positive+=int(summary["lottery_lower"]>.0001)
    return {"panels":len(data["cases"]),"material_prior_panels":positive,"min_exact_headroom":float(worst_margin)}


def panel(data,work,src,normalized=False):
    import torch
    assert torch.__version__==data["torch"] and np.__version__==data.get("numpy","2.2.6")
    assert sha(src.read_bytes())==data["qeval_sha256"]==QHASH
    # Reexpress the four operations of topk_of at this hash rather than invoking the author's reader.
    torch.set_num_threads(1)
    def pack(z):
        lp=torch.from_numpy(z.copy()).log_softmax(-1)
        v,k=lp.topk(128,dim=-1)
        rest=(1.-v.double().exp().sum(-1)).clamp_min(0.).float()
        return k.numpy().astype("<i8").tobytes()+v.float().numpy().astype("<f4").tobytes()+rest.numpy().astype("<f4").tobytes()
    reg=json.loads((HERE.parent/"publisher-transfer/raw-index.json").read_bytes())["files"]
    def get(rel):
        b=(work/rel).read_bytes()
        assert sha(b)==reg[rel]["sha256"] and len(b)==reg[rel]["bytes"]
        return b
    fam="smol360" if normalized else "smol135"
    key=fam+"/lambada";case=data["cases"][key];names=case["names"]
    orig=get(fam+"/packets/lambada/qeval.bin")
    if not normalized:assert sha(orig)==case["observed_packet_sha256"]
    count=0;changed=0;intervals=0;min_surplus=math.inf
    for j,row in enumerate(case["rows"]):
        expected=orig[j*1540:(j+1)*1540]
        assert sha(expected)==row["packet_sha256"]
        load=lambda n:np.load(io.BytesIO(get(fam+"/capture/"+n+"/"+row["id"]+".npy")),allow_pickle=False)[0]
        z=load(fam+"-teacher");cand=[load(s).astype(float) for s in names]
        norm=[exp_weights(c)[1] for c in cand]
        assert pack(z)==expected
        keep=np.frombuffer(expected,dtype="<i8",count=128)
        eligible=np.flatnonzero(z.astype(float)<float(z[keep].min())-(.001 if normalized else 0.))
        source=eligible[np.argsort(z[eligible],kind="stable")]
        for entry in row["worlds"]:
            a,b=entry["pair"];s=entry["shift"]
            alt=z.copy()
            if (s is not None if normalized else s>=0):
                contrast=cand[b]-cand[a]
                dest=eligible[np.argsort(contrast[eligible],kind="stable")]
                if normalized:
                    assert abs(s)<=.00025
                    alt[dest]=(z[source].astype(float)+s).astype("<f4")
                else:
                    alt[np.roll(dest,s)]=z[source]
            assert sha(alt.tobytes())==entry["row_sha256" if normalized else "sha256"] and pack(alt)==expected
            changed+=int(not np.array_equal(alt,z));count+=1
            # Derive p anew from the physically replayed alternative.
            ap,_=exp_weights(alt)
            for v,logz,interval in zip(cand,norm,entry["costs"]):
                center=logz-math.fsum(ap*v)
                # Taylor tail <1e-27, rounding budget for shifted grid/table and fsum <2^-41
                # in L1 and log partition on the guarded range. This padding is deliberately larger.
                guard=2**-39*(1+max(abs(v)))
                surplus=min(center-guard-interval[0],interval[1]-(center+guard))
                if surplus<0:raise ValueError("Alternative independent enclosure not nested")
                min_surplus=min(min_surplus,surplus);intervals+=1
    return {"physical_panel":key,"original_records":len(case["rows"]),"alternative_records":count,
            "changed_row_worlds":changed,"independent_cost_intervals":intervals,"minimum_nesting_margin":min_surplus}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,default=BASE/"publisher-transfer")
    parser.add_argument("--qeval-source",type=Path,default=BASE/"prospective-corpus/qeval-source.py")
    parser.add_argument("--rational-only",action="store_true")
    parser.add_argument("--normalizer",action="store_true")
    parser.add_argument("--late",action="store_true",help="Rational check only of late 4/5-file menus")
    args=parser.parse_args()
    if args.late and not args.rational_only:raise ValueError("Late rational mode requires --rational-only")
    blob=(HERE/("late.json" if args.late else "normalizer.json" if args.normalizer else "witnesses.json")).read_bytes()
    data=json.loads(blob)
    if args.normalizer and not args.late:assert sha(blob)=="86c5767542a7ffa9bc9fd9bf3f1149d7a20356ac763b45bff0b5f85b05135cf3"
    info=normalized_game(data) if args.normalizer or args.late else exact(data["cases"],data["summary"])
    info["witnesses_sha256"]=sha(blob)
    if not args.rational_only:
        with localcontext() as context:
            context.prec=80
            TABLE=np.asarray([float((Decimal(j)/16).exp()) for j in range(-2048,1)])
        info.update(panel(data,args.work,args.qeval_source,args.normalizer))
    print(json.dumps(info,sort_keys=True))
