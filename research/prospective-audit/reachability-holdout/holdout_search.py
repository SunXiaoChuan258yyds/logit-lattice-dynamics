"""All four searches on the registered grid using physical FP64 CPU head outputs."""
import json
import math
from decimal import Decimal,localcontext
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
ROOT=STUDY.parents[1]
BASE=ROOT.parent
sys.path[:0]=[str(ROOT/"experiments"),str(STUDY),str(STUDY/"reachability-followup")]
from pytorch_head import packet, qeval, sha
from rank_native_gguf import inspect,digest_file
from market_score import certified_softmax

GRID=(0,.5,1,2,4,8,16)
INWARD=(0,.5,2,8)
GAMMA=.0001


def outer(raw,rows):
    """Relax head/tail mass coupling and greedily fill sorted tail coordinates up to cutoff."""
    ids=np.frombuffer(raw[:1024],"<i8")
    words=np.frombuffer(raw[1024:1536],"<f4")
    tail=np.frombuffer(raw[1536:],"<f4")[0]
    a,b=rows
    za=certified_softmax(a)[2];zb=certified_softmax(b)[2]
    coeff=b.double().numpy()-a.double().numpy()
    tail_mask=np.ones(len(coeff),bool);tail_mask[ids]=False
    ordered=np.sort(coeff[tail_mask])
    D=Decimal.from_float
    zero=Decimal(0);one=Decimal(1)

    def cell(v):
        x=D(float(v))
        return [(D(float(np.nextafter(v,np.float32(to))))+x)/2 for to in (-np.inf,np.inf)]

    def extreme(mass,cap,arr):
        full=int(mass//cap)
        assert full < len(arr)
        return cap*sum((D(float(x)) for x in arr[:full]),zero)+(mass-full*cap)*D(float(arr[full]))

    with localcontext() as ctx:
        ctx.prec=70
        probs=[D(float(z)).exp() for z in words]
        intervals=[[x.exp() for x in cell(v)] for v in words]
        tail0=one-sum(probs);tlo,thi=cell(tail)
        tlo=max(zero,tlo,one-sum(i[1] for i in intervals));thi=min(one,thi,one-sum(i[0] for i in intervals))
        assert tlo<=thi and tail0>=0
        fixed=sum((p*D(float(x)) for p,x in zip(probs,coeff[ids])),zero)
        head_lo=head_hi=zero
        for (lo,hi),x in zip(intervals,coeff[ids]):
            z=D(float(x));head_lo+=min(lo*z,hi*z);head_hi+=max(lo*z,hi*z)
        cap=intervals[-1][1]
        shift_lo=D(float(za[0]))-D(float(zb[1]))-Decimal("1e-38")
        shift_hi=D(float(za[1]))-D(float(zb[0]))+Decimal("1e-38")
        def endpoint(x,to):return math.nextafter(float(x),to)
        central=[endpoint(fixed+extreme(tail0,probs[-1],ordered)+shift_lo,-math.inf),
                 endpoint(fixed+extreme(tail0,probs[-1],ordered[::-1])+shift_hi,math.inf)]
        relaxed=[endpoint(head_lo+extreme(tlo,cap,ordered)+(thi-tlo)*min(zero,D(float(ordered[0])))+shift_lo,-math.inf),
                 endpoint(head_hi+extreme(tlo,cap,ordered[::-1])+(thi-tlo)*max(zero,D(float(ordered[-1])))+shift_hi,math.inf)]
    return dict(central_probabilities_with_unit_mass_tail=central,outward_binary32_cell_relaxation=relaxed,
                central_tail_mass=float(tail0),rounded_tail_mass=float(tail),tail_cell=[float(tlo),float(thi)],
                rules_out_two_material_sides=(relaxed[0]>=-GAMMA or relaxed[1]<=GAMMA))


def save(path,data):
    if path.exists():
        assert path.read_bytes()==data
    else:
        with path.open("xb") as f:f.write(data)


def run():
    f=HERE/"capture.json";capture=json.loads(f.read_bytes())
    assert capture["registration_commit"]=="70f8b268b543deefa6a835fdbd8cde33dd23f74a"
    source=BASE/"prospective-corpus/qeval-source.py";_,lib=qeval(source);torch.set_num_threads(2)
    teacher=BASE/"publisher-transfer/weights/smol135-teacher.gguf"
    assert digest_file(teacher)==capture["models"]["teacher"]
    t=inspect(teacher,tensor_table=True)
    def weight(key,dtype):
        s=t[key]
        return torch.from_numpy(np.memmap(teacher,dtype=dtype,mode="c",offset=s["offset"],shape=tuple(s["shape"]))).double()
    W=weight("token_embd.weight","<f2");gains=weight("output_norm.weight","<f4")
    reports={}
    traces={}
    for key,row in capture["rows"].items():
        def load(k):
            p=HERE/"data"/row[k]["file"]
            assert digest_file(p)==row[k]["sha256"]
            return torch.from_numpy(np.load(p,allow_pickle=False))
        z=load("teacher");h0=load("anchor").double()
        a,b=load("bartowski"),load("mradermacher")
        d=b.double().log_softmax(0)-a.double().log_softmax(0)
        target=packet(lib["topk_of"],z.log_softmax(0))
        I=torch.from_numpy(np.frombuffer(target[:1024],"<i8").copy())
        logs=torch.from_numpy(np.frombuffer(target[1024:1536],"<f4").copy()).double()
        A=W[I]
        B=A.T@torch.linalg.inv(A@A.T)
        c=round(float(W[I[0]]@h0-logs[0])*2**20)/2**20
        h=h0+B@(logs+c-A@h0)
        anchor=W@h
        p=anchor.softmax(0)
        mask=torch.ones(len(z),dtype=torch.bool);mask[I]=False
        guard=torch.topk(anchor.masked_fill(~mask,-torch.inf),64).indices
        Q=torch.linalg.qr(W[torch.cat([I,guard])].T,mode="reduced").Q
        def null(v):return v-Q@(Q.T@v)
        n=null(p@W);n/=torch.linalg.norm(n)
        def flat(v):
            u=null(v);u-=n*(n@u)
            return u/torch.linalg.norm(u)
        direction=flat((p*(d-p@d))@W)
        radial=flat(h/gains.square())
        N=W@n
        trials=[];matched=[]
        extremes={}
        for sign in (-1,1):
            for length in GRID:
                for inward in INWARD:
                    x=h+sign*length*direction-inward*radial
                    linear=W@x
                    alpha=0.;iterations=0;failed=None
                    for iteration in range(16):
                        cur=linear+alpha*N
                        derivative=float(cur.softmax(0)@N)
                        if not math.isfinite(derivative) or abs(derivative)<1e-16:
                            failed="zero or nonfinite normalization derivative";break
                        residual=float(cur.logsumexp(0))-c
                        if abs(residual)<2e-14:break
                        alpha-=residual/derivative
                        iterations+=1
                    rec=dict(sign=sign,length=length,inward=inward,iterations=iterations)
                    if failed or not math.isfinite(alpha):
                        rec["failure"]=failed or "nonfinite normalization parameter"
                        trials.append(rec);continue
                    final=x+alpha*n
                    physical=W@final
                    lp=physical.log_softmax(0)
                    out=packet(lib["topk_of"],lp)
                    match=out==target
                    radius=float((final/gains).square().sum())
                    value=float(physical.softmax(0)@d)
                    rec.update(complete=match,radius_squared=radius,contrast=value,partition_residual=float(physical.logsumexp(0))-c,
                               target_id_slots=int((np.frombuffer(out[:1024],"<i8")==I.numpy()).sum()),
                               target_probability_words=int((np.frombuffer(out[1024:1536],"<u4")==np.frombuffer(target[1024:1536],"<u4")).sum()),
                               target_tail_equal=out[-4:]==target[-4:])
                    if match and radius<576.:
                        matched.append(value)
                        for label,mult in (("min",-1),("max",1)):
                            if label not in extremes or mult*value>mult*extremes[label][0]:
                                extremes[label]=(value,len(trials),final.clone(),sha(physical.numpy().tobytes()))
                    trials.append(rec)
        save(HERE/"data"/(key+".qeval"),target)
        artifacts={}
        for label,(value,index,operand,hashz) in extremes.items():
            blob=operand.numpy().astype("<f8").tobytes();name=key+"-"+label+".f64"
            save(HERE/"data"/name,blob)
            artifacts[label]=dict(file=name,operand_sha256=sha(blob),trial=index,contrast=value,logits_sha256=hashz,
                packet_sha256=sha(target),radius_squared=trials[index]["radius_squared"])
        reports[key]=dict(original_contrast=float(z.double().softmax(0)@d),head_free_outer=outer(target,(a,b)),
            target_sha256=sha(target),guard_ids=guard.tolist(),dyadic_log_partition=c,trials=len(trials),
            physical_packet_matches=sum(r.get("complete",False) for r in trials),matches_inside_ellipsoid=len(matched),
            smallest_matching_contrast=min(matched,default=None),largest_matching_contrast=max(matched,default=None),
            success=bool(matched and min(matched)<-GAMMA and max(matched)>GAMMA),extrema=artifacts)
        traces[key]=trials
        print(key,reports[key]["success"],len(matched),reports[key]["smallest_matching_contrast"],reports[key]["largest_matching_contrast"],flush=True)
    b=(json.dumps(traces,indent=2)+"\n").encode();save(HERE/"trials.json",b)
    result=dict(registration_commit=capture["registration_commit"],capture_sha256=digest_file(f),trial_table_sha256=sha(b),
        source_qeval_sha256=digest_file(source),torch=str(torch.__version__),threads=torch.get_num_threads(),
        backend="torch CPU FP64 head, FP64 log_softmax, released qeval topk writer",cases=reports,
        primary_denominator=len(reports),success_count=sum(x["success"] for x in reports.values()),
        total_trials=sum(x["trials"] for x in reports.values()))
    save(HERE/"results.json",(json.dumps(result,indent=2)+"\n").encode())


if __name__=="__main__":run()
