"""Interval proof for the exact real output head, and independent physical byte comparisons."""
from probe import HERE,HC,BASE,encoded,load_case,parts,interval,sha,file_sha
import argparse
import contextlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import numpy as np
from rank_hidden_control import Projection
from rank_native_gguf import inspect

@contextlib.contextmanager
def writer():
    cmd=[sys.executable,"-B",str(HERE/"probe.py"),"--writer"]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    n=struct.unpack("<I",proc.stdout.read(4))[0]
    version=proc.stdout.read(n).decode()
    def encode(z):
        proc.stdin.write(np.asarray(z,dtype="<f4").tobytes());proc.stdin.flush()
        ans=proc.stdout.read(1540)
        if len(ans)!=1540:raise RuntimeError("Partial qeval record")
        return ans
    try:yield encode,version
    finally:
        proc.stdin.close()
        if proc.wait(timeout=20):raise IOError("qeval subprocess failed")

def norminf(x):
    # Doubling bounds both binary64 row summation and the maximum. All arrays here have widths <=576.
    return 2*float(np.max(np.sum(np.abs(x),axis=1)))

def measure(W,h,d,off,c,targets,I,A,B,winf,binf,contraction):
    z=W@h
    # At most 576 products/additions. The factor 2^-42 exceeds gamma_1152, including separate multiplication.
    hmax=max(1.,float(np.abs(h).max()))
    fwd=2**-42*winf*hmax
    discrepancy=float(np.max(np.abs(z[I]-targets)))+2*fwd+2**-40
    coeff=2*binf/(1-contraction)*discrepancy
    eta=2*(fwd+winf*coeff)
    # The true fixed-top vector is h+B(AB)^-1(targets-Ah). eta bounds all its logit errors.
    p,ee,lz=parts(z)
    L,U=interval(z,d,off)
    scale=2*float(np.ptp(d))
    # |E_softmax(x) d-E_softmax(y) d| <= osc(d)*||x-y||_infty, by the covariance derivative.
    gaplo=L-scale*eta-2**-36
    gaphi=U+scale*eta+2**-36
    mask=np.ones(len(z),bool);mask[I]=False
    cutoff=float(np.min(z[I])-np.max(z[mask]))-2*eta-2**-36
    return z,dict(log_partition_minus_c=[lz[0]-c-eta-2**-36,lz[1]-c+eta+2**-36],
        candidate_gap=[gaplo,gaphi],minimum_cutoff_margin=cutoff,coefficient_correction_inf=coeff,
        full_logit_error_inf=eta,hidden_sha256=sha(h.astype("<f8").tobytes()))

def prove(target,mat,h0,d,off,gamma,radial_step=0.):
    W=mat.rows(slice(None)).astype(float)
    I=np.frombuffer(target[:1024],"<i8")
    logs=np.frombuffer(target[1024:1536],"<f4").astype(float)
    assert len(np.unique(I))==128 and np.all(logs[:-1]>=logs[1:])
    A=W[I];B=A.T@np.linalg.inv(A@A.T)
    winf=norminf(W);binf=norminf(B)
    contraction=norminf(np.eye(len(I))-A@B)+2**-42*norminf(A)*binf+2**-38
    assert contraction<1e-5
    # Exact dyadic target. Pick an integer common log-partition would move the anchor appreciably.
    # Choosing a dyadic grid near its true partition preserves the locked document's location in state space.
    raw=(W[I[0]]@h0)-logs[0]
    c=float(round(raw*2**20)/2**20)
    targets=logs+c
    assert np.max(np.abs(targets))<128 and np.all((targets-c)==logs)
    h=h0+B@(targets-A@h0)
    z=W@h
    p=np.exp(z-z.max());p/=p.sum()
    order=np.argsort(-z,kind="stable")
    guards=[i for i in order if i not in set(I)][:64]
    Q=np.linalg.qr(W[np.r_[I,guards]].T,mode="reduced")[0]
    def null(x):return x-Q@(Q.T@x)
    n=null(p@W);n/=np.linalg.norm(n)
    g=null(W.T@(p*(d-p@d)));g-=n*(n@g);g/=-np.linalg.norm(g)
    radial=null(h/(gamma**2));radial-=n*(n@radial);radial/=np.linalg.norm(radial)
    records=[]
    centers=[]
    brackets=[]
    for t in (0.,2.):
        u=h+t*g-radial_step*radial
        a=0.
        for j in range(12):
            zz=W@(u+a*n)
            lz=zz.max()+np.log(np.exp(zz-zz.max()).sum())
            pp=np.exp(zz-lz)
            a-=(lz-c)/((pp@W)@n)
        mid=u+a*n
        centers.append(mid)
        rows=[];bounds=[]
        for sign in (-1,1):
            x=mid+sign*0.0003*n
            x=x+B@(targets-A@x)
            brackets.append(x.copy())
            zs,info=measure(W,x,d,off,c,targets,I,A,B,winf,binf,contraction)
            # Euclidean norm is convex, so the two endpoint bounds cover their entire line segment.
            r=float(np.linalg.norm(x/gamma))
            pad=24*info['coefficient_correction_inf']/min(abs(gamma))+2**-28
            info['post_rms_scaled_squared_norm_upper']=(r+pad)**2+2**-28
            info['post_rms_scaled_squared_norm_lower']=max(0.,r-pad)**2-2**-28
            rows.append(zs);bounds.append(info)
        assert bounds[0]["log_partition_minus_c"][1]<0<bounds[1]["log_partition_minus_c"][0]
        margin=min(b["minimum_cutoff_margin"] for b in bounds)
        assert margin>0
        dz=float(np.max(np.abs(rows[1]-rows[0])))+sum(b["full_logit_error_inf"] for b in bounds)+2**-36
        harm=2*float(np.ptp(d))*dz+2**-36
        contrast=[bounds[0]["candidate_gap"][0]-harm,bounds[0]["candidate_gap"][1]+harm]
        rms=max(b['post_rms_scaled_squared_norm_upper'] for b in bounds)
        if radial_step:assert rms<576
        records.append(dict(gradient_step=t,normal_coordinate=float(a),bracket_half_width=0.0003,endpoints=bounds,segment_post_rms_ellipsoid_upper=rms,
                            segment_cutoff_lower=margin,segment_contrast=contrast))
    assert records[0]["segment_contrast"][0]>0.0001 and records[1]["segment_contrast"][1]<-.0001
    return dict(right_inverse_contraction_upper=contraction,W_inf_upper=winf,B_inf_upper=binf,common_log_partition=c,radial_inward_step=radial_step,
                minimum_distinct_reported_logp_gap=float(np.min(-np.diff(logs)[np.diff(logs)<0])),distinct_top_scores=len(set(logs)),
                roots=records),centers,brackets

def main(out,rms):
    row,d,off,path,mm,_=load_case()
    h=np.fromfile(HERE/"anchor.f32","<f4")
    r=json.loads((HERE/"results.json").read_bytes())
    assert sha(h.tobytes())==r["hidden_sha256"]
    zbase=np.load(HC/"data"/row["row"],allow_pickle=False)
    gt=inspect(path,tensor_table=True)['output_norm.weight']
    assert gt['type']=='F32' and gt['shape']==(576,) and gt['sha256']=='3b87f8e27335e67fc08f159cabfd2d18f205d6c5b225a6f978153552bf01d559'
    gamma=np.memmap(path,'<f4','r',offset=gt['offset'],shape=(576,)).astype(float)
    proj=Projection(BASE/"native-cache/bin",path,mm.info,batch=1)
    try:
        with writer() as (encode,version):
            packet=encode(zbase)
            assert sha(packet)==r["archived_record_sha256"]
            info,centers,brackets=prove(packet,mm,h.astype(float),d,off,gamma,0.5 if rms else 0.)
            if rms:
                (out/'rms-brackets.i64').write_bytes(np.rint(np.array(brackets)*2.**44).astype('<i8').tobytes())
                (out/'observed.qeval').write_bytes(packet)
            trials=[]
            for center in centers:
                raw=proj(center.astype("<f4")[None,:])[0]
                p=encode(raw)
                trials.append(dict(hidden_sha256=sha(center.astype("<f4").tobytes()),row_sha256=sha(raw.tobytes()),packet_sha256=sha(p),
                    equal_target=p==packet,equal_top_ids=p[:1024]==packet[:1024],equal_logps=int(np.count_nonzero(
                    np.frombuffer(p[1024:1536],"<u4")==np.frombuffer(packet[1024:1536],"<u4"))),equal_tail_bytes=p[-4:]==packet[-4:],
                    contrast=interval(raw,d,off)))
            hits=[];tested=0;same=0
            # Examine adjacent distinguishable half operands around zero in one low-amplitude final coordinate.
            for component in np.argsort(np.abs(h),kind="stable")[:0 if rms else 24]:
                v=h.copy();v[component]=0.
                z=proj(v[None,:])[0];pk=encode(z)
                for mul in (-8,-2,-1,1,2,8):
                    t=v.copy();t[component]=mul*2.**-24
                    zz=proj(t[None,:])[0];pp=encode(zz)
                    tested+=1;same+=pp==pk
                    delta=zz.astype(float)-z
                    if pp==pk and np.ptp(delta)>0:
                        hits.append(dict(component=int(component),subnormal_units=mul,base_row_sha256=sha(z.tobytes()),
                            alternative_row_sha256=sha(zz.tobytes()),packet_sha256=sha(pp),changed_logits=int(np.count_nonzero(delta)),
                            osc_diff=float(np.ptp(delta)),base_contrast=interval(z,d,off),alternative_contrast=interval(zz,d,off)))
            outdoc=dict(archived_qeval_sha256=sha(packet),anchor_logit_sha256=sha(zbase.tobytes()),ideal_certificate=info,output_norm_sha256=gt['sha256'],
                        binary32_ggml_trials_of_real_roots=trials,both_same_physical_record=trials[0]["packet_sha256"]==trials[1]["packet_sha256"],
                        nearby_small_coordinate_trials=tested,small_coordinate_equal_records=same,small_coordinate_nontrivial_hits=hits)
            (out/("certified-rms.json" if rms else "certified.json")).write_text(json.dumps(outdoc,indent=2)+"\n",encoding="utf-8",newline="\n")
            print("root gap intervals",[r["segment_contrast"] for r in info["roots"]],"physical",trials,"micro-hits",len(hits),flush=True)
    finally:proj.close()

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=HERE);ap.add_argument('--rms',action='store_true');args=ap.parse_args();main(args.out,args.rms)
