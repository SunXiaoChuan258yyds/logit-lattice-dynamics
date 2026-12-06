"""Score the prospectively specified reference packets on archived native logits."""
import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from paired_reference import PACK, SEEDS, normalized, write_row, read_row
from rank_consumer import cached_kld_rows, encode_teacher


ROOT=Path(__file__).resolve().parents[1]


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else _digest(f)


def _digest(f):
    h=hashlib.sha256()
    for block in iter(lambda:f.read(1<<20),b""):
        h.update(block)
    return h.hexdigest()


def rows_lfm(cache):
    names=["upgrade-%02d"%j for j in range(16)]
    def model(path):
        a=np.load(cache/path,mmap_mode="r")
        if a.shape !=(192,65536) or a.dtype!=np.float32:
            raise ValueError(f"Unexpected matrix: {path}")
        return a
    teacher=model("teacher-logits.npy")
    anchor=model("base-logits.npy")
    candidates=[model(n+".npy") for n in names]
    panel=json.loads((cache/"panel.json").read_bytes())
    if len(panel)!=192:
        raise ValueError("Incomplete LFM document panel")
    for i,r in enumerate(panel):
        yield dict(doc=r["doc"],position=r["position"],physical=i),teacher[i],np.stack([a[i] for a in candidates]),anchor[i]


def rows_qwen(cache):
    names=["teacher","A","B"]
    for case in range(10):
        for s in range(4):
            def key(b):
                return hashlib.sha256(f"qwen-transfer-v1|{case}|{s}|{b}".encode("ascii")).digest()
            for b in sorted(sorted(range(64),key=key)[:2]):
                arrays=[]
                for n in names:
                    p=cache/"ranges"/f"case{case}-stratum{s}-block{b}-{n}.f32"
                    if p.stat().st_size!=8*248320*4:
                        raise ValueError(f"Incomplete public range {p}")
                    arrays.append(np.memmap(p,dtype="<f4",mode="r",shape=(8,248320))[:,:248077])
                for j in range(8):
                    pos=512*s+8*b+j
                    yield dict(doc=case,position=pos,physical=2048*case+pos),arrays[0][j],np.stack([a[j] for a in arrays[1:]]),None


def score(mode,cache,out):
    out.mkdir(parents=True,exist_ok=True)
    source=rows_qwen if mode=="qwen" else rows_lfm
    expected_n,n_models,domain=(640,2,2) if mode=="qwen" else (192,16,1)
    ix=np.array(list(combinations(range(n_models),2)))
    records=[]
    measurements={}
    span=[]
    tail_ranges=[]
    tail_masses=[]
    radii={}
    seed_packets={}
    try:
        for n,(meta,z,q,anchor) in enumerate(source(cache)):
            if not np.isfinite(z).all() or not np.isfinite(q).all():
                raise FloatingPointError("Nonfinite source logits")
            records.append(meta)
            qlog=normalized(q)
            lp=normalized(z)
            p=np.exp(lp)
            scores={"truth": ((-qlog)@p+np.dot(p,lp))[None,:]}
            blobs=write_row(z,meta["physical"],domain,anchor)
            methods,info=read_row(blobs,qlog,anchor)
            for name,data in blobs.items():
                if name not in seed_packets:
                    seed_packets[name]=(out/(name+"-seed0.bin")).open("wb")
                seed_packets[name].write(data[:PACK])
            scores.update(methods)
            w=2 if len(z)<=65536 else 4
            for label,k in [("public",512),("compact",(PACK-4)//(w+2))]:
                if label=="compact" and k==512:
                    scores[label]=scores["public"]
                else:
                    ids,head=encode_teacher(z,k)
                    score=cached_kld_rows(np.broadcast_to(ids,(len(q),k)),np.broadcast_to(head,(len(q),k)),q,len(z))
                    scores[label]=np.maximum(score,0)[None,:]
            for name,data in scores.items():
                if not np.isfinite(data).all():
                    raise FloatingPointError("Nonfinite "+name)
                measurements.setdefault(name,[]).append(data.copy())
            for name,values in info.items():
                radii.setdefault(name,[]).append(values)
            head_ids,_=encode_teacher(z,256)
            in_tail=np.ones(len(z),dtype=bool)
            in_tail[head_ids]=False
            tail_q=qlog[:,in_tail]
            tail_ranges.append([np.ptp(tail_q[a]-tail_q[b]) for a,b in ix])
            tail_masses.append(float(np.float32(p[in_tail].sum())))
            span.append(np.asarray([np.ptp(qlog[a]-qlog[b]) for a,b in ix]))
            if (n+1)%32==0:
                print(mode,"positions processed",n+1,flush=True)
    finally:
        for f in seed_packets.values():
            f.close()
    if len(records)!=expected_n:
        raise ValueError("Incomplete panel")
    # Keep scores before any decision, as [position, packet seed, candidate].
    artifact=out/"scores.npz"
    np.savez_compressed(artifact,**{k:np.stack(v) for k,v in measurements.items()},
                        **{k+"_radius":np.array(v) for k,v in radii.items()},span=span,pairs=ix,tail_ranges=tail_ranges,tail_masses=tail_masses)
    (out/"positions.json").write_bytes((json.dumps(records,indent=2)+"\n").encode())
    manifest=dict(mode=mode,shape=[expected_n,n_models],bytes_per_packet=PACK,packet_seeds=SEEDS,substreams="PCG64 SeedSequence([20261207,domain,physical_row,codec,seed])",score_sha256=digest(artifact),witnesses={p.name:digest(p) for p in sorted(out.glob("*-seed0.bin"))})
    (out/"manifest.json").write_bytes((json.dumps(manifest,indent=2)+"\n").encode())


def summary(out):
    with np.load(out/"scores.npz") as z:
        true=z["truth"][:,0].mean(axis=0)
        ix=z["pairs"]
        n=len(z["truth"])
        pairs=len(ix)
        truth=true[ix[:,0]]-true[ix[:,1]]
        opt=np.argmin(true)
        stats={}
        seed_rows=[]
        bounds=[]
        for k in z.files:
            if k in ("pairs","truth","span","tail_ranges","tail_masses") or k.endswith("_radius"):
                continue
            # The public scorer reduces finite clipped FP32 rows in FP32.
            if k in ("public","compact"):
                mu=np.stack([z[k][:,0,m].astype("f4").mean() for m in range(len(true))])[None].astype(float)
            else:
                mu=z[k].astype(float).mean(axis=0)
            delta=mu[:,ix[:,0]]-mu[:,ix[:,1]]
            regret=true[np.argmin(mu,axis=1)]-true[opt]
            rev=delta*truth[None,:]<0
            error=delta-truth
            material=rev&(np.abs(truth[None,:])>=.0001)
            stats[k]=dict(gap_rmse=float(np.sqrt(np.mean(error**2))),mean_regret=float(regret.mean()),
                          worst_regret=float(regret.max()),mean_reversals=float(rev.sum(1).mean()),
                          mean_material_reversals=float(material.sum(1).mean()),correct_choice_rate=float(np.mean(np.argmin(mu,axis=1)==opt)),
                          deploy_seed0_choice=int(np.argmin(mu[0])),deploy_seed0_regret=float(regret[0]))
            for i in range(len(mu)):
                seed_rows.append(dict(method=k,seed=i,chosen=int(np.argmin(mu[i])),regret=float(regret[i]),reversals=int(rev[i].sum()),material=int(material[i].sum()),gap_rmse=float(np.sqrt(np.mean(error[i]**2)))))
            if k+"_radius" in z or k in ("head_tail","iid"):
                vocab=65536 if len(true)==16 else 248077
                w=2 if vocab<=65536 else 4
                u=2.0**-53
                cdf_tv=(vocab-1)*(u/(1-u)+2*u)
            if k+"_radius" in z:
                t,samples=z[k+"_radius"].T
                pcount=int(samples[0])
                if not np.all(samples==pcount):
                    raise ValueError("Inconsistent samples per row")
                # Treat decoded native probabilities as the numerical writer input;
                # reserve a separate allowance for float32 radius storage.
                spacing=np.abs(np.spacing(t.astype("f4"))).astype(float)
                width=z["span"]
                roundoff=((spacing[:,None]/2+2*t[:,None]*cdf_tv+2e-13)*width).mean(axis=0)+1e-11
                rad=np.sqrt(np.sum((t[:,None]*width)**2,axis=0)*np.log(2*pairs/.05)/pcount)/n+roundoff
                stats[k].update(mean_tv=float(t.mean()),paired_ids=pcount)
            elif k in ("head_tail","iid"):
                # The k3 likelihood-ratio range requires teacher coordinates not supplied
                # by its reader. The other two baselines have an observable envelope.
                if k=="iid":
                    width=z["span"]
                    scale=np.ones(n)
                    count=PACK//w
                    # No masses are stored for the direct teacher-ID sampler.
                    bias=(cdf_tv+2e-13)*width.mean(axis=0)+1e-11
                else:
                    width=z["tail_ranges"]
                    scale=z["tail_masses"]
                    count=(PACK-4-256*(w+4))//w
                    # Each rounded component has relative error <=2^-24 for
                    # positive normal FP32 masses. Bound its effect on the actual
                    # absolute log-ratio as the decoded masses may not sum to one.
                    # abs(log qB/qA) <= its oscillation for normalized candidates.
                    bias=((2**-24+2e-13)*z["span"]+scale[:,None]*cdf_tv*width).mean(axis=0)+1e-11
                rad=np.sqrt(np.sum((scale[:,None]*width)**2,axis=0)*np.log(2*pairs/.05)/(2*count))/n+bias
            if k+"_radius" in z or k in ("head_tail","iid"):
                choice=int(np.argmin(mu[0]))
                guard=[]
                for j,(a,b) in enumerate(ix):
                    if a==choice:
                        guard.append(delta[0,j]+rad[j])
                    elif b==choice:
                        guard.append(-delta[0,j]+rad[j])
                    bounds.append(dict(method=k,a=int(a),b=int(b),true_gap=float(truth[j]),estimate=float(delta[0,j]),
                                       halfwidth=float(rad[j]),decisive=int(abs(delta[0,j])>rad[j]),covered=int(abs(error[0,j])<=rad[j])))
                stats[k].update(seed0_regret_upper=max(0.,float(max(guard))),simultaneous_decisive=int(np.sum(np.abs(delta[0])>rad)),
                                simultaneous_covered=int(np.sum(np.abs(error[0])<=rad)),max_halfwidth=float(rad.max()))
        r=stats["residual"]["gap_rmse"]
        result=dict(positions=n,candidates=len(true),pairs=pairs,best=int(opt),true_means=true.tolist(),methods=stats,
                    forecast_beats_public_and_iid_by_25pct=bool(r<=.75*stats["public"]["gap_rmse"] and r<=.75*stats["iid"]["gap_rmse"]))
        if "anchor" in stats:
            result["forecast_shared_anchor_improves"]=bool(stats["anchor"]["gap_rmse"]<r)
        return result,seed_rows,bounds


def write_summary(out):
    result,seeds,bounds=summary(out)
    (out/"summary.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())
    for name,rows in [("seed-results.csv",seeds),("seed0-bounds.csv",bounds)]:
        with (out/name).open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["lfm","lfm-cpu","qwen"])
    ap.add_argument("--cache",type=Path)
    ap.add_argument("--results",type=Path)
    ap.add_argument("--summary-only",action="store_true")
    args=ap.parse_args()
    out=args.results or ROOT/"results"/("transfer-packets-"+args.mode)
    cache=args.cache or ROOT/"build"/{"lfm":"lfm-transfer","lfm-cpu":"lfm-transfer-cpu","qwen":"qwen-public-transfer"}[args.mode]
    if not args.summary_only:
        score(args.mode,cache,out)
    write_summary(out)
