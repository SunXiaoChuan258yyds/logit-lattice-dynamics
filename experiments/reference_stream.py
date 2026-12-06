"""Stream the full public Qwen panel, verify its files and compute the fixed row scores."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

import numpy as np

from rank_consumer import _bf16_round, _logsumexp
from rank_public_transfer import DATA, REV, ROOT, SOURCES, VALID, WIDTH, fetch_small, load_metadata, sha


LOCK="e584245fb99b59bf5387ef62441e00ed802639cb"
N=20480
ROW=WIDTH*4
CAP=128*(4*VALID)
KS=(512,(CAP//N-4)//6,8192,32768)
METHODS=("dense", "llama", *(f"k{k}" for k in KS))
ROW_FIELDS=["case","position",*(f"{m}_{s}" for m in METHODS for s in ("A","B"))]
RANGE_FIELDS=["case","first","rows","source","object","start","end","bytes","sha256"]


def write_json(dst, obj):
    part=dst.with_suffix(".tmp")
    part.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf8")
    part.replace(dst)


def dense_and_llama(z,a,b):
    def logp64(x):
        t=x.astype(np.float64)
        t-=t.max(axis=1,keepdims=True)
        return t-np.log(np.exp(t).sum(axis=1,keepdims=True))
    lp=logp64(z)
    p=np.exp(lp)
    def max_and_logsum(z):
        m=z.max(axis=1,keepdims=True)
        return m,np.log(np.exp(z-m).sum(axis=1,keepdims=True,dtype=np.float64)).astype(np.float32)
    m,lz=max_and_logsum(z)
    low=np.maximum(z.min(axis=1,keepdims=True),m-np.float32(16))
    scale=(m-low)/np.float32(65535)
    inv=np.divide(np.float32(1),scale,out=np.zeros_like(scale),where=scale!=0)
    codes=np.rint(inv*np.maximum(z-low,0)).astype(np.uint16)
    base=codes.astype(np.float32)*scale+((low-m)-lz)
    mask=base>np.float32(-16)
    weight=np.exp(base)
    scores={}
    for name,x in (("A",a),("B",b)):
        scores[f"dense_{name}"]=(p*(lp-logp64(x))).sum(axis=1)
        xm,xlz=max_and_logsum(x)
        scores[f"llama_{name}"]=(weight*((base-x)+(xm+xlz))).sum(axis=1,where=mask,dtype=np.float64)
    return scores


def score_rows(z,a,b):
    if not all(np.isfinite(v).all() for v in (z,a,b)):
        raise ValueError("nonfinite raw coordinates")
    scores=dense_and_llama(z,a,b)
    lp=z-_logsumexp(z)
    students=[]
    for name,v in (("A",a),("B",b)):
        norm=_logsumexp(v)
        students.append((name,v,norm,v.sum(axis=1)-np.float32(VALID)*norm[:,0]))
    for k in KS:
        candidates=np.argpartition(lp,-k,axis=1)[:,-k:]
        values=np.take_along_axis(lp,candidates,axis=1)
        order=np.argsort(-values,axis=1)
        ids=np.take_along_axis(candidates,order,axis=1)
        head_log_p=_bf16_round(np.take_along_axis(values,order,axis=1))
        head_weights=np.exp(head_log_p)
        log_mass=np.minimum(_logsumexp(head_log_p)[:,0],np.float32(-1e-7))
        tail_log=np.where(log_mass>np.float32(-np.log(2.)),
                          np.log(-np.expm1(np.minimum(log_mass,np.float32(-1e-30)))),
                          np.log1p(-np.exp(np.minimum(log_mass,np.float32(-np.log(2.))))))-np.float32(np.log(VALID-k))
        for name,v,norm,sum_log_q in students:
            head_log_q=np.take_along_axis(v,ids,axis=1)-norm
            head=(head_weights*(head_log_p-head_log_q)).sum(axis=1)
            tail=np.exp(tail_log)*(np.float32(VALID-k)*tail_log-(sum_log_q-head_log_q.sum(axis=1)))
            terms=head+tail
            scores[f"k{k}_{name}"]=np.maximum(terms,np.float32(0))
    if any(not np.isfinite(v).all() for v in scores.values()):
        raise ValueError("nonfinite row score")
    return scores


def raw_range(spec, hub, cached, failures):
    c,j,rows,source,path,start,end,total=spec
    length=end-start+1
    seed=cached/"seed"/f"{c}-{start}-{end}-{source}.f32"
    if seed.exists() and seed.stat().st_size==length:
        return seed.read_bytes()
    for attempt in range(10):
        try:
            url=f"{hub}/{DATA}/resolve/{REV}/{path}?download=true&range={start}-{end}"
            if attempt:
                url+=f"&retry={attempt}"
            req=Request(url,headers={"User-Agent":"python-requests/2.32.3","Range":f"bytes={start}-{end}",
                                     "Accept-Encoding":"identity"})
            with urlopen(req,timeout=100) as r:
                if r.status!=206 or r.headers.get("Content-Range")!=f"bytes {start}-{end}/{total}":
                    raise OSError(f"unexpected range {r.status} {r.headers.get('Content-Range')}")
                raw=r.read(length+1)
            if len(raw)!=length:
                raise OSError(f"short response {len(raw)} of {length}")
            return raw
        except (OSError,HTTPException) as exc:
            with failures.open("a",encoding="utf8") as f:
                f.write(json.dumps(dict(case=c,start=start,end=end,source=source,attempt=attempt+1,
                                        error=str(exc),utc=time.time()))+"\n")
            if attempt==9:
                raise
            time.sleep(min(60,1.5**attempt))


def specs(case, chunk, archived):
    for j in range(0,2048,chunk):
        rows=min(chunk,2048-j)
        for src,folder in SOURCES.items():
            path=f"{folder}/wiki2_r{case}.f32"
            prefix=(0 if src=="B" else 55)
            start=(0 if j==0 else j+prefix)*ROW
            end=(j+prefix+rows)*ROW-1
            yield case,j,rows,src,path,start,end,archived[path]["bytes"]


def publisher(cache,hub):
    output={}
    manifest=json.loads((cache/"metadata/manifest.json").read_bytes())
    files={x["path"]:x for x in manifest["files"]}
    for src,suffix in (("A","xe"),("B","td")):
        path=f"results/kl-wiki2-{suffix}.json"
        target=cache/"publisher"/path
        raw=target.read_bytes() if target.exists() else fetch_small(f"{hub}/{DATA}/raw/{REV}/{path}")
        if sha(raw)!=files[path]["sha256"]:
            raise ValueError(f"incorrect publisher report: {path}")
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(raw)
        report=json.loads(raw)
        cases={x["id"]:x for x in report["cases"]}
        output[src]=np.asarray([cases[f"wiki2_r{i}"]["position_kld"] for i in range(10)],dtype=float)
    return output


def process_case(c, args, archived, pub, old, pool, started):
    stage=args.cache/f"case{c}"
    stage.mkdir(parents=True,exist_ok=True)
    marker=stage/"done.json"
    if marker.exists():
        done=json.loads(marker.read_bytes())
        expected={s:archived[f"{d}/wiki2_r{c}.f32"]["sha256"] for s,d in SOURCES.items()}
        if (done["protocol"]!=LOCK or done["sha256"]!=expected or done["rows"]!=2048
                or any(sha((stage/n).read_bytes())!=s for n,s in done["files"].items())):
            raise ValueError(f"invalid finished case {c}")
        print(f"case {c} previously verified",flush=True)
        return done
    work=list(specs(c,args.chunk,archived)); pending={}
    next_index=0
    def fill():
        nonlocal next_index
        while len(pending)<args.workers and next_index<len(work):
            i=next_index;next_index+=1
            pending[i]=pool.submit(raw_range,work[i],args.hub,args.cache,args.cache/"failures.jsonl")
    fill()
    digest={s:hashlib.sha256() for s in SOURCES}
    error={"A":0.,"B":0.}; overlap=0.; completed_bytes=0
    with (stage/"rows.csv").open("w",encoding="ascii",newline="") as f, (stage/"ranges.csv").open("w",encoding="ascii",newline="") as g:
        scores=csv.DictWriter(f,fieldnames=ROW_FIELDS,lineterminator="\n");scores.writeheader()
        ranges=csv.DictWriter(g,fieldnames=RANGE_FIELDS,lineterminator="\n");ranges.writeheader()
        for i in range(0,len(work),3):
            arrays=[]
            for n in range(i,i+3):
                case,j,rows,src,path,start,end,total=work[n]
                raw=pending.pop(n).result()
                fill()
                digest[src].update(raw)
                ranges.writerow(dict(zip(RANGE_FIELDS,(c,j,rows,src,path,start,end,len(raw),sha(raw)))))
                completed_bytes+=len(raw)
                offset=55*ROW if j==0 and src!="B" else 0
                areas=np.frombuffer(raw,dtype="<f4",offset=offset).reshape(rows,WIDTH)
                arrays.append(areas)
            for off in range(0,rows,4):
                count=min(4,rows-off)
                values=score_rows(*(x[off:off+count,:VALID] for x in arrays))
                for s in ("A","B"):
                    v=values[f"dense_{s}"]
                    error[s]=max(error[s],float(np.max(np.abs(v-pub[s][c,j+off:j+off+count]))))
                for r in range(count):
                    position=j+off+r
                    record={m:float(v[r]) for m,v in values.items()}
                    for k in (512,8192,32768):
                        for s in ("A","B"):
                            ref=old.get((c,position,k,s))
                            if ref is not None:
                                overlap=max(overlap,abs(ref-record[f"k{k}_{s}"]))
                    scores.writerow(dict(case=c,position=position,**record))
            f.flush();g.flush()
            write_json(args.cache/"progress.json",dict(protocol=LOCK,current_case=c,case_rows=j+rows,
                       finished_rows=c*2048+j+rows,case_bytes=completed_bytes,run_seconds=time.monotonic()-started,
                       max_dense_error=error,max_previous_sample_error=overlap,updated_utc=time.time()))
            if (j+rows)%256==0:
                print(f"case {c}: {j+rows}/2048 rows, publisher max {max(error.values()):.3g}, sample max {overlap:.3g}",flush=True)
    actual={s:d.hexdigest() for s,d in digest.items()}
    for src,folder in SOURCES.items():
        if actual[src]!=archived[f"{folder}/wiki2_r{c}.f32"]["sha256"]:
            raise ValueError(f"full source hash discrepancy: {c}/{src}")
    if max(error.values())>1e-12 or overlap>2e-5:
        raise ValueError(f"dense or sparse replay discrepancy: {c},{error},{overlap}")
    done=dict(protocol=LOCK,case=c,rows=2048,bytes=completed_bytes,sha256=actual,max_publisher_error=error,
              max_previous_sample_abs_error=overlap,files={n:sha((stage/n).read_bytes()) for n in ("rows.csv","ranges.csv")})
    write_json(marker,done)
    # The three startup blocks live exclusively in our new seed directory.
    if c==0:
        seed=(args.cache/"seed").resolve()
        for source in SOURCES:
            end=(32+(0 if source=="B" else 55))*ROW-1
            entry=(seed/f"0-0-{end}-{source}.f32").resolve()
            if entry.parent==seed and entry.exists():
                entry.unlink()
    return done


def run(args):
    args.cache.mkdir(parents=True,exist_ok=True)
    args.out.mkdir(parents=True,exist_ok=True)
    args.hub=args.hub.rstrip("/")
    if not 1<=args.workers<=8 or args.chunk not in (16,32,64):
        raise ValueError("use 1–8 workers and 16, 32 or 64 rows per chunk")
    for attempt in range(5):
        try:
            archived=load_metadata(args.sample_cache,args.hub)
            pub=publisher(args.sample_cache,args.hub)
            break
        except (OSError,HTTPException):
            if attempt==4:
                raise
            time.sleep(2**attempt)
    with (args.sample_results/"rows.csv").open(encoding="utf8",newline="") as f:
        old={(int(r["case"]),int(r["position"]),int(r["method"][5:]),s):float(r[s])
             for r in csv.DictReader(f) if r["vocab"]=="valid" and r["method"].startswith("mlx_k") for s in ("A","B")}
    if len(old)!=640*3*2:
        raise ValueError("previous sample incomplete")
    started=time.monotonic()
    with ThreadPoolExecutor(args.workers) as pool:
        receipts=[process_case(c,args,archived,pub,old,pool,started) for c in range(10)]
    for name in ("rows.csv","ranges.csv"):
        out=args.out/name
        tmp=out.with_suffix(".tmp")
        with tmp.open("wb") as dest:
            for c in range(10):
                with (args.cache/f"case{c}"/name).open("rb") as inp:
                    head=inp.readline()
                    if c==0:
                        dest.write(head)
                    dest.write(inp.read())
        tmp.replace(out)
    write_json(args.out/"source-verification.json",dict(protocol=LOCK,dataset=REV,storage_cap=CAP,ks=KS,
               valid_vocab=VALID,scored_rows=N,cases=receipts,total_bytes=sum(r["bytes"] for r in receipts),
               rows_sha256=sha((args.out/"rows.csv").read_bytes()),ranges_sha256=sha((args.out/"ranges.csv").read_bytes()),
               numpy=np.__version__))


def time_old_sample(args):
    """Time only the scoring kernel on the archived sample, with I/O outside the clock."""
    file=args.sample_results/"ranges.csv"
    with file.open(encoding="utf8",newline="") as f:
        entries=list(csv.DictReader(f))
    groups={}
    for item in entries:
        key=tuple(int(item[name]) for name in ("case","stratum","block"))
        groups.setdefault(key,{})[item["source"]]=item
    wall=cpu=0.
    positions=0
    for key,sources in sorted(groups.items()):
        rows=[]
        for name in SOURCES:
            record=sources[name]
            raw=(args.sample_cache/record["path"]).read_bytes()
            if sha(raw)!=record["sha256"]:
                raise ValueError(f"changed prior range {key}/{name}")
            rows.append(np.frombuffer(raw,dtype="<f4").reshape(8,WIDTH)[:,:VALID])
        for start in (0,4):
            w,c=time.perf_counter(),time.process_time()
            score_rows(*(a[start:start+4] for a in rows))
            wall+=time.perf_counter()-w
            cpu+=time.process_time()-c
            positions+=4
    if positions!=640:
        raise ValueError("incomplete timing panel")
    args.cache.mkdir(parents=True,exist_ok=True)
    write_json(args.cache/"reader-timing.json",dict(positions=positions,methods=list(METHODS),batch_size=4,
               score_wall_seconds=wall,score_process_cpu_seconds=cpu,forward_passes=0,
               range_index_sha256=sha(file.read_bytes()),numpy=np.__version__))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hub",default="https://huggingface.co")
    p.add_argument("--chunk",type=int,default=32)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--cache",type=Path,default=ROOT/"build/qwen-storage-stream")
    p.add_argument("--sample-cache",type=Path,default=ROOT/"build/qwen-public-transfer")
    p.add_argument("--sample-results",type=Path,default=ROOT/"results/rank-public-transfer")
    p.add_argument("--out",type=Path,default=ROOT/"results/reference-storage")
    p.add_argument("--time-old-sample",action="store_true")
    args=p.parse_args()
    if args.time_old_sample:
        time_old_sample(args)
    else:
        run(args)
