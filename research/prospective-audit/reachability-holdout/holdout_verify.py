"""Check all four denominators, eight physical extrema, and the tail outer bounds independently."""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BASE=ROOT.parent
sys.path[:0]=[str(ROOT/"experiments"),str(HERE.parent/"reachability-followup"),str(HERE.parent)]
from pytorch_head import sha,packet,qeval
from rank_native_gguf import inspect,digest_file
from market_score import certified_softmax
from verified_storage import pair_sum


def real_contrast(z,d,offset):
    p,err,_=certified_softmax(z)
    central=float(pair_sum(p*d))
    slack=err*float(np.ptp(d))+(1+float(np.max(np.abs(d))))*2**-35
    return [math.nextafter(central+offset[0]-slack,-math.inf),math.nextafter(central+offset[1]+slack,math.inf)]


def linear_optimum(blob,coef,upper):
    """Explicit vertices of the grouped head/tail LP, with one variable for the tail mass."""
    ids=np.frombuffer(blob[:1024],"<i8")
    a=np.frombuffer(blob[1024:1536],"<f4");q=np.frombuffer(blob[1536:],"<f4")[0]
    def sides(x):
        z=np.asarray(x,dtype=np.float64)
        return [(z+np.asarray(np.nextafter(x,np.float32(sign)),dtype=np.float64))/2 for sign in (-np.inf,np.inf)]
    lo,hi=map(np.exp,sides(a))
    t0,t1=sides(q);t0=max(float(t0),1-math.fsum(hi));t1=min(float(t1),1-math.fsum(lo))
    if upper:coef=-coef
    outside=np.ones(len(coef),bool);outside[ids]=False
    costs=coef[ids];hidx=np.argsort(costs,kind="stable")
    marginal=np.sort(coef[outside]);cap=hi[-1]
    # Vertices occur when a head coordinate or a sorted tail coordinate hits capacity.
    widths=hi[hidx]-lo[hidx]
    pref=np.r_[0,np.cumsum(widths)]
    residual=1-math.fsum(lo)
    knots=[t0,t1]+[residual-u for u in pref if t0<=residual-u<=t1]
    knots.extend(i*cap for i in range(math.ceil(t0/cap),math.floor(t1/cap)+1))
    constant=float(np.dot(lo,costs))
    def f(t):
        extra=max(0.,residual-t)
        filled=np.minimum(widths,np.maximum(0.,extra-pref[:-1]))
        k=math.floor(t/cap)
        return constant+float(np.dot(filled,costs[hidx]))+cap*math.fsum(marginal[:k])+(t-k*cap)*marginal[k]
    opt=min(map(f,knots))
    return -opt if upper else opt


def verify():
    result=json.loads((HERE/"results.json").read_bytes())
    capture=json.loads((HERE/"capture.json").read_bytes())
    trace=json.loads((HERE/"trials.json").read_bytes())
    assert result["capture_sha256"]==digest_file(HERE/"capture.json") and result["trial_table_sha256"]==digest_file(HERE/"trials.json")
    assert result["registration_commit"]==capture["registration_commit"]=="70f8b268b543deefa6a835fdbd8cde33dd23f74a"
    _,api=qeval(BASE/"prospective-corpus/qeval-source.py");torch.set_num_threads(2)
    gguf=BASE/"publisher-transfer/weights/smol135-teacher.gguf"
    assert digest_file(gguf)==capture["models"]["teacher"]
    native=inspect(gguf,tensor_table=True);t=native["token_embd.weight"];g=native["output_norm.weight"]
    W=torch.from_numpy(np.memmap(gguf,dtype="<f2",mode="c",offset=t["offset"],shape=tuple(t["shape"]))).double()
    gains=np.memmap(gguf,dtype="<f4",mode="r",offset=g["offset"],shape=(576,)).astype(float)
    cases={}
    for key,item in result["cases"].items():
        rows=capture["rows"][key]
        def load(which):
            p=HERE/"data"/rows[which]["file"];assert digest_file(p)==rows[which]["sha256"]
            return np.load(p,allow_pickle=False).astype(float)
        a,b,z=[load(k) for k in ("bartowski","mradermacher","teacher")]
        target=(HERE/"data"/(key+".qeval")).read_bytes()
        assert target==packet(api["topk_of"],torch.from_numpy(z).float().log_softmax(0))
        assert sha(target)==item["target_sha256"]
        za,zb=certified_softmax(a)[2],certified_softmax(b)[2]
        lower=math.nextafter(za[0]-zb[1],-math.inf);upper=math.nextafter(za[1]-zb[0],math.inf)
        d=b-a;offset=(lower,upper)
        certified_original=real_contrast(z,d,offset)
        assert certified_original[0]<=item["original_contrast"]<=certified_original[1]
        grid={(r["sign"],r["length"],r["inward"]) for r in trace[key]}
        assert grid=={(s,l,t) for s in (-1,1) for l in (0,.5,1,2,4,8,16) for t in (0,.5,2,8)}
        assert len(trace[key])==item["trials"]==56 and all(r["iterations"]<=16 for r in trace[key])
        good=[r for r in trace[key] if r.get("complete",False) and r["radius_squared"]<576]
        assert len(good)==item["matches_inside_ellipsoid"]
        assert sum(r.get("complete",False) for r in trace[key])==item["physical_packet_matches"]
        outer=item["head_free_outer"]["outward_binary32_cell_relaxation"]
        lp=[linear_optimum(target,d,False)+lower,linear_optimum(target,d,True)+upper]
        assert outer[0]<=lp[0]+1.e-11 and outer[1]>=lp[1]-1.e-11
        extrema={}
        for label,choose in (("min",min),("max",max)):
            info=item["extrema"][label]
            assert info["contrast"]==choose(r["contrast"] for r in good)
            p=HERE/"data"/info["file"];assert digest_file(p)==info["operand_sha256"]
            h=np.fromfile(p,"<f8");radius=math.fsum((h/gains)**2)
            logits=torch.mv(W,torch.from_numpy(h))
            actual=packet(api["topk_of"],logits.log_softmax(0))
            assert actual==target and sha(logits.numpy().tobytes())==info["logits_sha256"] and radius<576
            signed=real_contrast(logits.numpy(),d,offset)
            assert signed[0]<=info["contrast"]<=signed[1] and outer[0]<=signed[0]<=signed[1]<=outer[1]
            extrema[label]=dict(outward_contrast=signed,radius_squared=radius,packet_sha256=sha(actual))
        wins=extrema["min"]["outward_contrast"][1]<-.0001 and extrema["max"]["outward_contrast"][0]>.0001
        assert wins==item["success"]
        cases[key]=dict(original_contrast_enclosure=certified_original,cell_lp_numerical_check=lp,extrema=extrema,success=wins)
    assert len(cases)==4 and sum(v["success"] for v in cases.values())==result["success_count"] and result["total_trials"]==224
    return dict(results_sha256=digest_file(HERE/"results.json"),checked_physical_extrema=8,cases=cases)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path);args=p.parse_args()
    data=(json.dumps(verify(),indent=2)+"\n").encode()
    if args.out:args.out.write_bytes(data)
    else:print(data.decode())
