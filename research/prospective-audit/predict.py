"""Produce the frozen packet-only forecasts for a family, with no dense-outcome input."""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))
from market_score import RECORD, SCALE, certified_softmax, pair_bounds
from paired_reference import normalized

POINT = ("uniform", "grouped", "geometric", "arithmetic", "single_by_id")
GAMMA = 0.0001
POSITIONS = {64, 80, 96, 112}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, obj):
    data = (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode("utf8")
    if path.exists() and path.read_bytes() != data:
        raise FileExistsError(f"Output already contains different evidence: {path}")
    tmp = path.with_name(path.name+".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def public_inputs(root):
    meta = json.loads((root/"meta.json").read_bytes())
    if (not isinstance(meta,dict) or not isinstance(meta.get("family"),str) or not meta["family"]
            or not isinstance(meta.get("names"),list) or not all(isinstance(n,str) for n in meta["names"])
            or not isinstance(meta.get("rows"),list) or type(meta.get("valid")) is not int):
        raise ValueError("Invalid capture metadata, names list, row list, or valid vocabulary")
    names = sorted(meta["names"])
    if (len(names) < 3 or len({n.casefold() for n in names}) != len(names)
            or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", n) or n.casefold()=="teacher" for n in names)):
        raise ValueError("Expected at least three distinct safe candidate IDs")
    rows=meta["rows"]
    if not rows or len(rows)%4 or any(not isinstance(r,dict) or not isinstance(r.get("corpus"),str)
            or not r["corpus"] or not isinstance(r.get("id"),str) or not r["id"]
            or type(r.get("position")) is not int for r in rows):
        raise ValueError("Invalid corpus, article ID, or integer position in capture")
    names_by_case = {(r["corpus"],r["id"]) for r in rows}
    if len(names_by_case)*4!=len(rows):
        raise ValueError("Duplicate or incomplete article records")
    for i in range(0,len(rows),4):
        block=rows[i:i+4]
        if (len({(r["corpus"],r["id"]) for r in block})!=1
                or [r["position"] for r in block]!=sorted(POSITIONS)):
            raise ValueError("The capture must preserve the four planned positions per contiguous article")
    if "distinct_tensor_candidates" in meta:
        inventory=meta["distinct_tensor_candidates"]
        if (not isinstance(inventory,dict) or set(inventory)!=set(names)
                or any(not isinstance(v,str) or not re.fullmatch("[0-9a-f]{64}",v) for v in inventory.values())
                or len(set(inventory.values()))!=len(names)):
            raise ValueError("The audited candidate file digests disagree with the capture IDs")
    if (meta.get("positions",sorted(POSITIONS))!=sorted(POSITIONS)
            or meta.get("tokenizer_input_rows",len(names_by_case))!=len(names_by_case)):
        raise ValueError("The context-position header disagrees with the row records")
    if len({r["corpus"] for r in meta["rows"]}) != 2:
        raise ValueError("Expected both prespecified corpora")
    nrows, valid = len(meta["rows"]), int(meta["valid"])
    if valid <= 512:
        raise ValueError("Expected a nonempty tail")
    inputs = {"meta.json": digest(root/"meta.json"), "head512.bin": digest(root/"head512.bin")}
    if (root/"head512.bin").stat().st_size!=nrows*512*RECORD.itemsize:
        raise ValueError("The packet byte count differs from the ordered row manifest")
    packets=np.fromfile(root/"head512.bin",dtype=RECORD).reshape(nrows,512)
    arrays=[]
    for name in names:
        allowed=root/(name+".npy")
        if allowed.resolve().parent!=root.resolve() or allowed.is_symlink():
            raise ValueError(f"Nonlocal candidate {name}")
        inputs[allowed.name]=digest(allowed)
        arr=np.load(allowed, mmap_mode="r", allow_pickle=False)
        if arr.shape!=(nrows,valid) or arr.dtype.str!="<f4":
            raise ValueError(f"Invalid candidate matrix {name}: {arr.shape} {arr.dtype}")
        arrays.append(arr)
    return meta, names, packets, arrays, inputs


def capped_tail(log_shape, mass, cap):
    """Proportional normalization under a common upper cap; log weights avoid underflow."""
    tail=np.zeros_like(log_shape)
    free=np.arange(len(tail))
    if mass < 0 or mass > len(tail)*cap + 1.e-13:
        raise ValueError("Infeasible residual mass and cutoff")
    while len(free) and mass>0:
        logs=log_shape[free]
        weights=np.exp(logs-logs.max())
        proposal=weights*(mass/weights.sum())
        high=proposal>cap
        if not np.any(high):
            tail[free]=proposal
            break
        clipped=free[high]
        tail[clipped]=cap
        mass=max(0.,mass-len(clipped)*cap)
        free=free[~high]
    return tail


def point_scores(packet, z):
    ids=packet["id"].astype(np.int64)
    ticks=packet["ticks"].astype(np.int64)
    if (len(set(ids))!=512 or np.any(ids>=z.shape[1]) or np.any(ticks<0)
            or np.any(ticks[1:]>ticks[:-1]) or int(ticks.sum())>SCALE):
        raise ValueError("Invalid packet")
    head=ticks/SCALE
    mass=1.-float(head.sum())
    mask=np.ones(z.shape[1],dtype=bool)
    mask[ids]=False
    cap=(int(ticks[-1])+1)/SCALE
    lq=normalized(z)
    tail_q=lq[:,mask]
    # Public point diagnostics are KLs to the chosen teacher proxy, exact up
    # to binary64. All scores within a method share its teacher entropy.
    head_positive=head>0
    h_entropy=float(head[head_positive]@np.log(head[head_positive]))
    h=h_entropy - lq[:,ids]@head
    entropy=mass*math.log(mass) if mass else 0.
    scores={"uniform":h + entropy - mass*(math.log(int(mask.sum()))+tail_q.mean(axis=1)),
            "grouped":h + entropy - mass*np.logaddexp.reduce(tail_q,axis=1)}
    # Keep every stored downward-rounded head mass. At a rounding boundary
    # these fixed point masses may leave more tail mass than the nominal cap
    # can accommodate. Relax the cap only for the point predictor; certificate
    # endpoints continue to use the original head cells and tail cutoff.
    cap=max(cap,mass/int(mask.sum()))
    shapes={"geometric":tail_q.mean(axis=0),
            "arithmetic":np.logaddexp.reduce(tail_q,axis=0)-math.log(len(z)),
            "single_by_id":tail_q[0]}
    for method,shape in shapes.items():
        w=capped_tail(shape,mass,cap)
        active=w>0
        scores[method]=h+float(w[active]@np.log(w[active]))-tail_q@w
    return scores


def ticks(value, upper):
    n,d=float(value).as_integer_ratio()
    return -((-n*SCALE)//d) if upper else (n*SCALE)//d


def row_pair_ticks(packet, z):
    logz=[certified_softmax(a)[2] for a in z]
    upper=np.zeros((len(z),len(z)),dtype=np.int64)
    for a,b in combinations(range(len(z)),2):
        lo,hi=pair_bounds(packet,z[a],z[b],logz[a],logz[b])
        upper[a,b]=ticks(hi,True)
        upper[b,a]=-ticks(lo,False)
    return upper


def first(trajectory, threshold, choice):
    # shape (steps, candidates, candidates). Diagonal zero is legitimate at gamma>0.
    scores=trajectory.max(axis=2)
    values=scores.min(axis=1) if choice is None else scores[:,choice]
    crossing=np.flatnonzero(values<=threshold)
    return int(crossing[0]) if len(crossing) else len(values)


def trajectory(upper,replies,order):
    upper, replies=upper[order],replies[order]
    return upper.sum(axis=0) + np.concatenate([np.zeros_like(upper[:1]),np.cumsum(replies-upper,axis=0)])


def cell(names, docs, points, bounds):
    order_ids=sorted(docs)
    groups=[np.array(docs[d]) for d in order_ids]
    h=np.stack([bounds[g].sum(axis=0) for g in groups])
    lo=-h.transpose(0,2,1)
    doc_scores={m:np.stack([points[m][g].mean(0) for g in groups]) for m in POINT}
    gaps={m:a[:,:,None]-a[:,None,:] for m,a in doc_scores.items()}
    gaps["midpoint"]=(h+lo)/(2*4*SCALE)
    # Least-squares additive projection gives a point action in possible
    # nontransitive midpoint cases; pair and cost metrics use raw gaps.
    doc_scores["midpoint"]=gaps["midpoint"].mean(axis=2)
    ranking=sorted(range(len(names)),key=lambda j:(doc_scores["uniform"][:,j].mean(),names[j]))
    a,b=ranking[:2]
    priority=sorted(range(len(groups)),key=lambda i:(-int(h[i,a,b]-lo[i,a,b]),order_ids[i]))
    den=4*len(groups)*SCALE
    tau=den//10000
    crossings={}
    paths={}
    for m in gaps:
        if m=="midpoint":
            path=trajectory(2*h,h+lo,priority)
            threshold=2*tau
        else:
            path=trajectory(h,np.clip(gaps[m]*(4*SCALE),lo,h),priority)
            threshold=tau
        crossings[m]={"fixed":first(path,threshold,a),"any":first(path,threshold,None)}
        paths[m]=(path[:,a,:].max(axis=1)/(den*(2 if m=="midpoint" else 1))).tolist()
    crossings["half_panel"]={"fixed":math.ceil(len(groups)/2)}
    return {"doc_ids":order_ids,"positions_per_doc":4,"denominator":den,"threshold_ticks":tau,
            "initial":names[a],"runner_up":names[b],"order":[order_ids[i] for i in priority],
            "predicted_crossings":crossings,"upper_ticks":h.tolist(),
            "predicted_upper_excess_by_budget":paths,
            "mean_point_scores":{m:{name:float(v) for name,v in zip(names,t.mean(axis=0))} for m,t in doc_scores.items()},
            "per_doc_scores":{m:a.tolist() for m,a in doc_scores.items()},
            "per_doc_gaps":{m:a.tolist() for m,a in gaps.items()},
            "predicted_winner":{m:names[int(np.argmin(a.mean(axis=0)))] for m,a in doc_scores.items()}}


def run(root,out):
    meta,names,packets,arrays,inputs=public_inputs(root)
    n,m=len(packets),len(names)
    points={method:np.empty((n,m)) for method in POINT}
    bounds=np.empty((n,m,m),dtype=np.int64)
    for i,pkt in enumerate(packets):
        z=np.stack([a[i].astype(float) for a in arrays])
        row=point_scores(pkt,z)
        for method in POINT:
            points[method][i]=row[method]
        bounds[i]=row_pair_ticks(pkt,z)
    cells={}
    for corpus in sorted({r["corpus"] for r in meta["rows"]}):
        docs={}
        for i,r in enumerate(meta["rows"]):
            if r["corpus"]==corpus:
                docs.setdefault(r["id"],[]).append(i)
        cells[corpus]=cell(names,docs,points,bounds)
    result={"format":1,"family":meta["family"],"names":names,"valid":meta["valid"],"gamma":GAMMA,
            "input_sha256":inputs,"cells":cells,"bytes_per_doc":{"packet":4*512*RECORD.itemsize,
            "full":4*int(meta["valid"])*4},"prediction_source_sha256":digest(Path(__file__))}
    out.mkdir(parents=True,exist_ok=True)
    dump(out/"predictions.json",result)
    with (out/"prediction-summary.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["family","corpus","N","initial","runner_up","method","predicted_fixed","predicted_any","point_winner"])
        for source,c in cells.items():
            for method,r in c["predicted_crossings"].items():
                w.writerow([meta["family"],source,len(c["doc_ids"]),c["initial"],c["runner_up"],method,r["fixed"],r.get("any",""),c["predicted_winner"].get(method,"")])
    print(json.dumps({"family":meta["family"],"predictions_sha256":digest(out/"predictions.json")},ensure_ascii=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    run(args.capture,args.output)
