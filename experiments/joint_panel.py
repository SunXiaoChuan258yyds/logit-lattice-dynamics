"""Run the locked joint-risk and random-dependence tests on saved, label-free rows."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

from dependence_envelope import evaluate_logits
from joint_cert import joint_bounds

ROOT = Path(__file__).resolve().parents[1]
RATES = (0., .001, .01, .05, 1.)
MODELS = ("distilgpt2", "opt-125m", "pythia-1b")
NAMES = ("raw", "weighted", "midrange", "first_order")


def origins(z, p):
    low, high = float(z.min()), float(z.max())
    middle = (low+high)/2
    coeff = 1-2*p

    def first_order(a):
        d = np.abs(z-a)
        return float(np.dot(p,d)+np.max(coeff*d))

    ratio = (math.sqrt(5)-1)/2
    c, d = high-ratio*(high-low), low+ratio*(high-low)
    fc, fd = first_order(c), first_order(d)
    for _ in range(32):
        if fc < fd:
            high, d, fd = d, c, fc
            c = high-ratio*(high-low)
            fc = first_order(c)
        else:
            low, c, fc = c, d, fd
            d = low+ratio*(high-low)
            fd = first_order(d)
    best = min((low, c, d, high), key=first_order)
    return dict(zip(NAMES, (0.,float(p@z),middle,best),strict=True))


def balanced_population(clean, full, fractional, eps):
    # An extreme point has m unit entries and at most one fractional entry.
    n = len(clean)
    m = math.floor(n*eps)
    all_gains = full-clean
    if m >= n:
        return float(np.mean(full))
    order = np.argsort(-all_gains, kind="stable")
    top = float(np.sum(all_gains[order[:m]]))
    excluded_top = np.full(n, top)
    if m:
        chosen = order[:m]
        excluded_top[chosen] += all_gains[order[m]] - all_gains[chosen]
    return float(np.mean(clean) + np.max(excluded_top + fractional-clean)/n)


def measure(z, model, article, position, theta):
    raw = z
    z = z.astype(np.float64)
    p = np.exp(z-z.max())
    p /= p.sum()
    centers = origins(z,p)
    key = dict(model=model, article=article, position=int(position), sha256=hashlib.sha256(raw.tobytes()).hexdigest())
    rows = []
    for name,a in centers.items():
        radii = 2.**-8*np.abs(z-a) + 2.**-134
        for eps in sorted(set((*RATES,theta))):
            bounds = joint_bounds(p,radii,eps)
            rows.append(dict(**key, origin=name, center=a, rate=eps,
                             lower=bounds.lower, upper=bounds.upper))
    phases = []
    for name,grid,center in (("h.25",.25,0.),("h1",1.,0.),("h2",2.,0.),("bf16_raw","bf16",0.),
                             ("bf16_weighted","bf16",centers["weighted"])):
        phases.append(dict(**key, grid=name, **evaluate_logits(z,p,grid,center)))
    return rows, phases


def write_csv(path, records):
    # Freeze the gzip header as well as its contents.
    import io
    with path.open("wb") as stream, gzip.GzipFile(fileobj=stream,mode="wb",filename="",mtime=0) as gz:
        with io.TextIOWrapper(gz, encoding="utf8", newline="") as out:
            writer=csv.DictWriter(out,fieldnames=list(records[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


def collect(folder, dest, model):
    with np.load(folder/f"joint-{model}.npz",allow_pickle=False) as cache:
        scores, articles, pos = cache["scores"], cache["article_id"].astype(str), cache["position"]
    if scores.ndim != 2 or scores.dtype != np.float32 or scores.shape[0]!=len(pos) or len(articles)!=len(pos):
        raise ValueError("Bad cache schema")
    if len(set(articles)) != len(articles)//2 or len(articles)>96 or set(pos)!={32,64}:
        raise ValueError("Article panel does not follow the protocol")
    if len(set(zip(articles,pos)))!=len(pos):
        raise ValueError("Duplicate article position")
    count = len(articles)
    theta = .01*count - math.floor(.01*count)
    rows, phases = [], []
    for i in np.lexsort((pos,articles)):
        joint, phase = measure(scores[i],model,articles[i],pos[i],theta)
        rows.extend(joint); phases.extend(phase)
    dest.mkdir(exist_ok=True,parents=True)
    write_csv(dest/f"{model}-joint.csv.gz", rows)
    write_csv(dest/f"{model}-phase.csv.gz", phases)


def read_rows(path):
    with gzip.open(path,"rt",encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def summarize(dest, model):
    rows = read_rows(dest/f"{model}-joint.csv.gz")
    phase = read_rows(dest/f"{model}-phase.csv.gz")
    keys = sorted({(r["article"],int(r["position"])) for r in rows})
    docs = sorted({k[0] for k in keys})
    if keys!=[(d,v) for d in docs for v in [32,64]]:
        raise ValueError("Missing paired articles")
    joint = {(r["article"],int(r["position"]),r["origin"],float(r["rate"])):r for r in rows}
    phases = {(r["article"],int(r["position"]),r["grid"]):r for r in phase}
    rates = sorted({float(r["rate"]) for r in rows})
    if len(joint)!=len(rows) or len(rows)!=len(keys)*len(NAMES)*len(rates) or len(phases)!=len(phase) or len(phase)!=len(keys)*5:
        raise ValueError("Incomplete records")
    ids = np.random.default_rng(627019).integers(len(docs),size=(4000,len(docs)))
    def sample(v): return v.reshape(len(docs),2).mean(axis=1)[ids].mean(axis=1)
    def interval(v): return list(map(float,np.quantile(v,[.025,.975])))
    def obs(name,eps,field): return np.array([float(joint[(*key,name,eps)][field]) for key in keys])
    def dep(grid,field): return np.array([float(phases[(*key,grid)][field]) for key in keys])
    theta = .01*len(keys)-math.floor(.01*len(keys))
    table = []
    for name in NAMES:
        for eps in RATES:
            lo, hi = obs(name,eps,"lower"), obs(name,eps,"upper")
            if np.min(hi-lo) < -5e-10:
                raise ArithmeticError("Inverted joint bounds")
            table.append(dict(origin=name,rate=eps,lower=lo.mean(),upper=hi.mean(),
                              max_width=float(np.max(hi-lo))))
    ref = obs("weighted",.01,"lower")
    test = obs("first_order",.01,"upper")
    gain = 1-test.mean()/ref.mean()
    replacement = {}
    for name in NAMES:
        replacement[name] = {field:balanced_population(obs(name,0,field),obs(name,1,field),obs(name,theta,field),.01)
                             for field in ("lower","upper")}
    output = {}
    for grid in ("h.25","h1","h2","bf16_raw","bf16_weighted"):
        names=("common","systematic","independent","jensen","conditional_upper","conditional_witness","variance","range_bound")
        values={n:dep(grid,n) for n in names}
        if np.any(values["conditional_upper"]+1e-9 < values["conditional_witness"]):
            raise ArithmeticError("Inverted dependence bounds")
        gaps=values["jensen"]-values["common"]
        residual=values["jensen"]-values["systematic"]
        out={n:float(q.mean()) for n,q in values.items()}
        out.update(closure=float(1-residual.mean()/gaps.mean()),
                   closure_interval=interval(1-sample(residual)/sample(gaps)),
                   independent_closure=float(1-(values["jensen"]-values["independent"]).mean()/gaps.mean()),
                   residual_mean=float(residual.mean()),residual_max=float(residual.max()),
                   max_quadrature_delta=float(dep(grid,"quadrature_delta").max()),
                   achievable=float(np.maximum.reduce([values[n] for n in ("systematic","independent","conditional_witness")]).mean()))
        output[grid]=out
    return dict(articles=len(docs),rows=len(keys),joint=table,gain=float(gain),gain_interval=interval(1-sample(test)/sample(ref)),
                targeted=replacement,dependence=output)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path)
    ap.add_argument("--model",choices=MODELS)
    ap.add_argument("--dest",type=Path,default=ROOT/"results/joint")
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    if args.cache:
        collect(args.cache,args.dest,args.model)
    elif not args.model:
        result={model:summarize(args.dest,model) for model in MODELS}
        path=args.dest/"summary.json"
        if args.write:
            path.write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode("utf8"))
        else:
            sys.path.insert(0,str(ROOT))
            from reproduce import same
            same(result,json.loads(path.read_text("utf8")),"joint check")
        print(json.dumps({m:{"articles":v["articles"],"gain":v["gain"],"h1":v["dependence"]["h1"]["closure"]}
                          for m,v in result.items()},indent=2))
