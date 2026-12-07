"""Acquire one OS-random paid pilot on each *old* panel; no prospective input supported."""
import argparse
import hashlib
import json
import math
import secrets
import shutil
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import study

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
sys.path.insert(0,str(REPO/"experiments"))
from market_score import certified_softmax, opened_bounds


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def seal(path,obj):
    raw=(json.dumps(obj,indent=2,allow_nan=False)+"\n").encode()
    if path.exists():
        if path.read_bytes()!=raw:
            raise ValueError("This run has already been sealed")
        return
    with path.open("xb") as stream:
        stream.write(raw)


def info(panel):
    if panel=="Qwen":
        o=json.loads((study.RESULT/"market/fixed-orders.json").read_bytes())
        return o["methods"]["initial_runner_up"]["case_order"],o["candidate_order"],study.load_qwen
    o=json.loads((study.RESULT/"market_cross_family/order.json").read_bytes())
    return o["static_order"],o["point_ranking"],study.load_lfm


def unrank(n,m,rank):
    chosen=[]
    for i in range(n):
        if m==0:
            break
        branch=math.comb(n-i-1,m-1)
        if rank<branch:
            chosen.append(i)
            m-=1
        else:
            rank-=branch
    if rank!=0 or m!=0:
        raise ValueError("Invalid combinatorial rank")
    return chosen


def draw(folder):
    if (folder/"draw.json").exists():
        raise FileExistsError("A draw already exists; reuse it, without rerolling")
    trials={}
    for panel in ("Qwen","LFM"):
        order,names,loader=info(panel)
        n=len(order)
        m=math.ceil(n/8)
        rank=secrets.randbelow(math.comb(n,m))
        selected=unrank(n,m,rank)
        lo,hi,_,proxy,tau=loader(truth=False)
        seal(folder/(panel+"-public.json"),{"order":order,"names":names,"lo":lo.astype(np.int64).tolist(),
             "hi":hi.astype(np.int64).tolist(),"proxy":np.clip(proxy,lo,hi).tolist(),"tau":tau})
        trials[panel]={"n":n,"m":m,"rank":rank,"total_possible_subsets":math.comb(n,m),
             "selected":selected,"ids":[order[i] for i in selected],"public_sha256":sha(folder/(panel+"-public.json"))}
    seal(folder/"draw.json",{"randomness":"OS-backed secrets.randbelow over lexicographic subset ranks; fixed m=ceil(N/8); no replacement draws","panels":trials})


def case_bounds(teacher,candidates):
    p=certified_softmax(teacher)
    z=np.asarray(candidates,dtype=float)
    part=[certified_softmax(a)[2] for a in z]
    return [math.ceil(opened_bounds(p,z[0],z[j],part[0],part[j])[1]*(1<<40)) for j in range(1,len(z))]


def read_qwen(raw,ids,names):
    src=study.RESULT/"market"
    manifests=json.loads((src/"teacher-receipt.json").read_bytes())["receipts"]
    rec={(r["spec"]["case"],r["spec"]["position"]):r for r in manifests}
    specs=json.loads((src/"selection.json").read_bytes())["rows"]
    arrays=[]
    for name in names:
        if sha(raw/(name+".npy"))!=json.loads((src/"captures"/(name+"-run.json")).read_bytes())["sha256"]:
            raise ValueError("Candidate file mismatch")
        arrays.append(np.load(raw/(name+".npy"),mmap_mode="r",allow_pickle=False))
    seen=[]
    sums={d:np.zeros(len(names)-1,dtype=np.int64) for d in ids}
    for i,r in enumerate(specs):
        doc=r["case"]
        if doc not in sums:
            continue
        f=raw/r["npy"]
        # One actual file read; hash both the content and the logical FP32 reply.
        from io import BytesIO
        record=f.read_bytes()
        teacher=np.load(BytesIO(record),allow_pickle=False)
        receipt=rec[doc,r["position"]]
        if hashlib.sha256(record).hexdigest()!=receipt["npy_sha256"] or hashlib.sha256(teacher.tobytes()).hexdigest()!=receipt["range_sha256"]:
            raise ValueError("Selected Qwen full-record identity differs from its archive")
        sums[doc]+=case_bounds(teacher[:248070],[a[i,:248070] for a in arrays])
        seen.append({"id":doc,"position":r["position"],"sha256":receipt["range_sha256"],"full_payload":teacher.nbytes,
                     "npy_header":len(record)-teacher.nbytes})
    return sums,seen,{"teacher_archive_setup_bytes":0,"case_access":"one file read per selected old FP32 row"}


def read_lfm(archive,ids,names):
    src=study.RESULT/"lfm-transfer-cpu"
    meta=json.loads((src/"manifest.json").read_bytes())["variants"]
    rows=json.loads((src/"panel.json").read_bytes())
    seen=[]
    sums={d:np.zeros(len(names)-1,dtype=np.int64) for d in ids}
    with tempfile.TemporaryDirectory(prefix="historical-paid-pilot-") as tmp, ZipFile(archive) as zipper:
        folder=Path(tmp)
        paths={}
        for name in ["teacher",*names]:
            spec=meta[name]["logits"]
            path=folder/spec["file"]
            member=zipper.getinfo("build/lfm-transfer-cpu/"+spec["file"])
            with zipper.open(member) as read,path.open("wb") as write:
                shutil.copyfileobj(read,write)
            if sha(path)!=spec["sha256"]:
                raise ValueError("LFM archive member digest mismatch")
            paths[name]=path
            if name=="teacher":
                setup={"teacher_archive_setup_bytes":member.file_size,"teacher_zip_compressed_bytes":member.compress_size,
                       "case_access":"one seek and exact-length read from the staged seekable teacher NPY per selected row"}
        matrices=[np.load(paths[n],mmap_mode="r",allow_pickle=False) for n in names]
        try:
            with paths["teacher"].open("rb") as f:
                if np.lib.format.read_magic(f)!=(1,0):
                    raise ValueError("Unexpected old NPY version")
                shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
                if shape!=(192,65536) or fortran or dtype.str!="<f4":
                    raise ValueError("Unexpected LFM source shape")
                start=f.tell()
                setup["npy_header"]=start
                for i,r in enumerate(rows):
                    doc=r["doc"]
                    if doc not in sums:
                        continue
                    f.seek(start+i*65536*4)
                    payload=f.read(65536*4)
                    if len(payload)!=65536*4:
                        raise IOError("Truncated selected row")
                    sums[doc]+=case_bounds(np.frombuffer(payload,dtype="<f4"),[a[i] for a in matrices])
                    seen.append({"id":doc,"position":r["position"],"sha256":hashlib.sha256(payload).hexdigest(),
                                 "full_payload":len(payload),"npy_header":0})
        finally:
            for a in matrices:
                a._mmap.close()
    return sums,seen,setup


def run(folder,qwen,lfm):
    lock=json.loads((folder/"draw.json").read_bytes())
    for panel,read,raw in (("Qwen",read_qwen,qwen),("LFM",read_lfm,lfm)):
        trial=lock["panels"][panel]
        source=folder/(panel+"-public.json")
        if sha(source)!=trial["public_sha256"]:
            raise ValueError("Changed public forecasting inputs")
        obj=json.loads(source.read_bytes())
        order,names=obj["order"],obj["names"]
        pilot=np.array(unrank(trial["n"],trial["m"],trial["rank"]))
        if pilot.tolist()!=trial["selected"] or [order[i] for i in pilot]!=trial["ids"]:
            raise ValueError("The selected records differ from the sealed random draw")
        sums,rows,setup=read(raw,trial["ids"],names)
        lo,hi,proxy=(np.asarray(obj[k],dtype=float) for k in ("lo","hi","proxy"))
        tau=obj["tau"]
        frame=np.arange(len(lo))
        mask=np.isin(frame,pilot)
        schedule=np.concatenate([pilot,frame[~mask]])
        x=np.full_like(lo,np.nan)
        for i in pilot:
            x[i]=np.minimum(hi[i],sums[order[i]])
        k=study.outliers(len(lo),len(pilot))
        result={}
        for label,valid in (("logical",False),("tolerance_90",True)):
            low,high=study.extremes(lo,hi,x,proxy,frame,pilot,mask,schedule,k,valid)
            result[label]=[max(len(pilot),study.first(low,tau)),max(len(pilot),study.first(high,tau))]
        for name,forecast in (("midpoint",(lo+hi)/2),("public_proxy",proxy)):
            forecast=forecast.copy()
            forecast[mask]=x[mask]
            result[name]=max(len(pilot),study.first(study.trajectory(hi[schedule],forecast[schedule]),tau))
        if len(rows)!=len(pilot)*(8 if panel=="Qwen" else 4):
            raise ValueError("Missing paid observations")
        out={"panel":panel,"historical":True,"draw_sha256":sha(folder/"draw.json"),"public_sha256":sha(source),
             "selected_ids":trial["ids"],"selected_opened_upper_ticks":x[pilot].astype(np.int64).tolist(),
             "rows":rows,"logical_paid_payload_bytes":sum(r["full_payload"] for r in rows),
             "selected_npy_header_bytes":sum(r["npy_header"] for r in rows),"archive_setup":setup,
             "max_unseen_violations":k,"forecasts_after_pilot":result}
        seal(folder/(panel+"-forecast.json"),out)


def score(folder):
    lock=json.loads((folder/"draw.json").read_bytes())
    result={}
    for panel,trial in lock["panels"].items():
        pred=folder/(panel+"-forecast.json")
        obj=json.loads(pred.read_bytes())
        lo,hi,x,point,tau=info(panel)[2]()
        listed=np.asarray(obj["selected_opened_upper_ticks"])
        pilot=np.array(trial["selected"])
        worst=int(np.max(np.abs(listed-x[pilot])))
        if worst:
            raise ValueError(f"{panel} pilot bounds differ from archived outward integers by {worst} ticks")
        rest=np.flatnonzero(~np.isin(np.arange(len(lo)),pilot))
        order=np.concatenate([pilot,rest])
        truth=max(len(pilot),study.first(study.trajectory(hi[order],x[order]),tau))
        result[panel]={"forecast_sha256":sha(pred),"audited_paid_pilot_schedule_cost":truth,
                       "direct_static_cost":study.first(study.trajectory(hi,x),tau),
                       "covered":obj["forecasts_after_pilot"]["tolerance_90"][0]<=truth<=obj["forecasts_after_pilot"]["tolerance_90"][1],
                       "pilot_max_tick_error":worst}
    seal(folder/"scored.json",result)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step",choices=("draw","read","score"))
    ap.add_argument("--folder",type=Path,default=HERE/"physical-draw")
    ap.add_argument("--old-qwen",type=Path)
    ap.add_argument("--old-lfm-zip",type=Path)
    args=ap.parse_args()
    args.folder.mkdir(parents=True,exist_ok=True)
    if args.step=="draw":
        draw(args.folder)
    elif args.step=="read":
        if args.old_qwen is None or args.old_lfm_zip is None:
            ap.error("read requires --old-qwen and --old-lfm-zip")
        run(args.folder,args.old_qwen,args.old_lfm_zip)
    else:
        score(args.folder)
