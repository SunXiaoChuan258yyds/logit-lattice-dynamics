"""Fetch and score the frozen Qwen EXL3 WikiText-2 panel without downloading weights."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import struct
import time
from urllib.request import Request, urlopen

import numpy as np

from rank_consumer import _logsumexp, cached_kld_rows, encode_teacher


ROOT = Path(__file__).resolve().parents[1]
LOCK = "8645d84bf1f3281564c77d51f2c697c631ec11ce"
REV = "5294aa9ab94b0956742fc4c6528c21c1c3c08e42"
MANIFEST_SHA256 = "0ab761974b4a095eea91767d6e2e770b1c51d7d7b3c42daf689bf3faab06560e"
DATA = "datasets/jyohukuchan/qwen38-flash-next-bf16-logits"
SOURCES = {"teacher": "reference", "A": "candidate-xestrata", "B": "candidate-turboderp-exl3-3.05bpw"}
WIDTH, VALID = 248320, 248077
BLOCK_ROWS = 8
FIELDS = ["case", "stratum", "block", "first", "source", "path", "byte_start", "byte_end",
          "source_bytes", "source_sha256", "sha256"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def csv_out(path, rows):
    part = path.with_suffix(".tmp")
    with part.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    part.replace(path)


def blocks():
    for case in range(10):
        for stratum in range(4):
            selected = sorted(range(64), key=lambda b: sha(f"qwen-transfer-v1|{case}|{stratum}|{b}".encode("ascii")))[:2]
            for block in sorted(selected):
                yield case, stratum, block, stratum*512 + block*BLOCK_ROWS


def fetch_small(url):
    with urlopen(Request(url, headers={"User-Agent":"python-requests/2.32.3"}), timeout=40) as r:
        return r.read(8_000_001)


def load_metadata(cache, hub):
    folder = cache/"metadata"
    top = "manifest.json"
    filenames = [top, "corpus/all-cases.json", "corpus/wiki2-scored-inputs.json", "vocab.json",
                 *(f"{s}/manifest.json" for s in SOURCES.values())]
    loaded, archived = {}, {}
    for name in filenames:
        dst = folder/name
        if dst.exists():
            data = dst.read_bytes()
        else:
            if hub is None:
                raise FileNotFoundError(dst)
            data = fetch_small(f"{hub}/{DATA}/raw/{REV}/{name}")
        if len(data) > 8_000_000:
            raise ValueError(f"oversize metadata: {name}")
        parsed = json.loads(data)
        if name == top:
            if sha(data)!=MANIFEST_SHA256 or parsed["teacher_revision"] != "de4b8e4d43b917e7706784d8bb445c9af86a3540":
                raise ValueError("unexpected dataset manifest or teacher revision")
            archived = {i["path"]: i for i in parsed["files"]}
        elif sha(data) != archived[name]["sha256"] or len(data) != archived[name]["bytes"]:
            raise ValueError(f"metadata digest: {name}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.write_bytes(data)
        loaded[name] = parsed
    if loaded["vocab.json"]["valid_token_ids"] != list(range(VALID)):
        raise ValueError("unexpected valid vocabulary")
    tables = {n: {c["id"]: c for c in v["cases"]} for n,v in loaded.items() if n not in (top,"vocab.json")}
    for case in range(10):
        id_ = f"wiki2_r{case}"
        full = tables["corpus/all-cases.json"][id_]["token_ids"]
        cut = tables["corpus/wiki2-scored-inputs.json"][id_]["token_ids"]
        if len(cut) != 2048 or full[55:] != cut:
            raise ValueError(f"prefix mismatch on {id_}")
        for source, folder in SOURCES.items():
            m = tables[f"{folder}/manifest.json"][id_]
            ids = cut if source == "B" else full
            accepted = {sha(json.dumps(ids,separators=(",",":")).encode()),
                        sha(struct.pack(f"<{len(ids)}i", *ids))}
            if (m["input_token_ids_sha256"].removeprefix("sha256:") not in accepted
                    or m["shape"] != [len(ids),WIDTH] or m["positions"] != list(range(len(ids)))
                    or m["nonfinite_count"] or Path(m["logits_file"]).name != f"{id_}.f32"):
                raise ValueError(f"manifest mismatch on {id_}/{source}")
    return archived


def get_range(cache, hub, archived, spec):
    c,s,b,j,src = spec
    key = f"{SOURCES[src]}/wiki2_r{c}.f32"
    entry = archived[key]
    total = entry["bytes"]
    row = j + (0 if src == "B" else 55)
    start, length = row*WIDTH*4, BLOCK_ROWS*WIDTH*4
    end = start+length-1
    if total != WIDTH*4*(2048 if src=="B" else 2103):
        raise ValueError(f"source length mismatch: {key}")
    rel = f"ranges/case{c}-stratum{s}-block{b}-{src}.f32"
    dst = cache/rel
    receipt = dst.with_suffix(".sha256")
    if dst.exists() and receipt.exists() and dst.stat().st_size == length:
        digest = sha(dst.read_bytes())
        if digest != receipt.read_text().strip():
            raise ValueError(f"local digest mismatch: {dst}")
    else:
        for attempt in range(5):
            try:
                url=f"{hub}/{DATA}/resolve/{REV}/{key}?download=true&range={start}-{end}"
                req=Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
                                          "User-Agent":"python-requests/2.32.3"})
                with urlopen(req, timeout=90) as r:
                    if r.status != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{total}":
                        raise OSError(f"Range rejected ({r.status}, {r.headers.get('Content-Range')})")
                    raw = r.read(length+1)
                if len(raw) != length:
                    raise OSError(f"Short range {len(raw)}/{length}")
                digest = sha(raw)
                part = dst.with_suffix(".part")
                part.write_bytes(raw)
                part.replace(dst)
                receipt.write_text(digest+"\n", encoding="ascii")
                break
            except (OSError, TimeoutError) as error:
                if attempt == 4:
                    raise OSError(f"cannot fetch {key} at {start}-{end}: {error}") from error
                time.sleep(2**attempt)
    return dict(zip(FIELDS,[c,s,b,j,src,rel,start,end,total,entry["sha256"],digest]))


def collect(cache, out, hub, workers):
    (cache/"ranges").mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    archived = load_metadata(cache,hub)
    specs = [(*block,src) for block in blocks() for src in SOURCES]
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(get_range,cache,hub,archived,spec) for spec in specs]
        collected = []
        for f in as_completed(futures):
            collected.append(f.result())
            if len(collected)%12 == 0:
                print(f"verified ranges {len(collected)}/{len(futures)}",flush=True)
    collected.sort(key=lambda r: (r["case"],r["stratum"],r["block"],list(SOURCES).index(r["source"])))
    released=out/"ranges.csv"
    if released.exists():
        with released.open(encoding="utf8",newline="") as f:
            prior=list(csv.DictReader(f))
        if prior!=[{k:str(v) for k,v in row.items()} for row in collected]:
            raise ValueError("downloaded blocks differ from the existing published range index")
    else:
        csv_out(released,collected)


def dense_kls(teacher, a, b):
    def logp(z):
        shifted = z.astype(np.float64) - float(z.max())
        return shifted - np.log(np.exp(shifted).sum())
    t = logp(teacher)
    p = np.exp(t)
    return tuple(float((p*(t-logp(y))).sum()) for y in (a,b))


def llama_kls(teacher, a, b):
    """Portable row replay of llama.cpp b13032 perplexity.cpp, lines 72-105 and 191-235."""
    def max_and_logsum(z):
        m = z.max()
        return m, np.float32(np.log(np.exp(z-m).sum(dtype=np.float64)))
    m, logsum = max_and_logsum(teacher)
    low = max(teacher.min(), m-np.float32(16))
    scale = (m-low)/np.float32(65535)
    if scale == 0:
        codes = np.zeros(teacher.size,dtype=np.uint16)
    else:
        dist = np.maximum(teacher-low, np.float32(0))
        codes = np.rint(dist*(np.float32(1)/scale)).astype(np.uint16)
    logp = (codes.astype(np.float32)*scale) + ((low-m)-logsum)
    keep = logp > np.float32(-16)
    lp = logp[keep]
    weights = np.exp(lp)
    def score(candidate):
        m, logsum = max_and_logsum(candidate)
        return float((weights*((lp-candidate[keep])+(m+logsum))).sum(dtype=np.float64))
    return score(a), score(b)


def score_row(teacher,a,b):
    if any(not np.isfinite(z).all() for z in (teacher,a,b)):
        raise ValueError("nonfinite source logit")
    yield "dense_fp64", *dense_kls(teacher,a,b), (0,0,0.,0.)
    yield "llama_uint16", *llama_kls(teacher,a,b), (0,0,0.,0.)
    logp = teacher-_logsumexp(teacher)
    for k in (512,8192,32768):
        ids,head = encode_teacher(teacher,k)
        raw = [float(cached_kld_rows(ids,head,z,teacher.size)) for z in (a,b)]
        if not np.isfinite(raw).all():
            raise ValueError("nonfinite cached divergence")
        tie = boundary_effect(logp,a,b,ids,head)
        yield f"mlx_k{k}", *[max(0.,v) for v in raw], tie


def boundary_effect(logp,a,b,ids,head):
    """Exact-form raw-gap variation if equal FP32 head boundary values are permuted."""
    cut = logp[ids[-1]]
    tied = np.flatnonzero(logp == cut)
    chosen = ids[logp[ids] == cut]
    n = chosen.size
    if n == tied.size:
        return int(tied.size),int(n),0.,0.
    d = np.sort(b[tied].astype(float)-a[tied].astype(float))
    selected = np.sum(b[chosen].astype(float)-a[chosen].astype(float))
    weights = np.exp(head.astype(float))
    residual = max(-np.expm1(float(np.float32(-1e-7))),1-float(weights.sum()))
    coefficient = weights[-1]-residual/(len(logp)-len(ids))
    bounds = sorted((coefficient*(float(d[:n].sum())-selected),
                     coefficient*(float(d[-n:].sum())-selected)))
    return len(tied),n,*bounds


def design_summary(windows):
    """Ten windows x four equal-size strata x two SRSWOR blocks x eight positions."""
    if windows.shape != (10,4,2,8):
        raise ValueError(f"incomplete panel {windows.shape}")
    block_means = windows.mean(axis=3)
    mean = float(block_means.mean())
    se = float(np.sqrt((1-2/64)*block_means.var(axis=2,ddof=1).sum()/(2*40**2)))
    residuals = windows - windows.mean(axis=(2,3),keepdims=True)
    prev,following = residuals[:,:,:,:-1].ravel(),residuals[:,:,:,1:].ravel()
    lag = float(np.corrcoef(prev,following)[0,1]) if prev.std() and following.std() else None
    return dict(mean=mean,se=se,lo95=mean-1.959963984540054*se,hi95=mean+1.959963984540054*se,
                pooled_within_block_lag1=lag)


def summarize(out, rows):
    methods = ["dense_fp64","llama_uint16","mlx_k512","mlx_k8192","mlx_k32768"]
    table, cases = [], []
    def block_order(r):
        return (int(r["case"]),int(r["stratum"]),int(r["block"]),int(r["position"]))
    for vocab in ("valid","full"):
        reference = None
        for method in methods:
            data = sorted([r for r in rows if (r["vocab"],r["method"]) == (vocab,method)],key=block_order)
            if len(data) != 640:
                raise ValueError(f"wrong row count: {vocab}, {method}")
            A,B,gap = (np.array([float(r[col]) for r in data]).reshape(10,4,2,8) for col in ("A","B","gap"))
            if reference is None:
                reference = gap
            stats = design_summary(gap)
            error = design_summary(gap-reference)
            win = int(np.sign(stats["mean"]))
            truth = float(reference.mean())
            regret = None if not win and truth else (abs(truth) if win!=np.sign(truth) else 0.)
            row = dict(vocab=vocab,method=method,A=float(A.mean()),B=float(B.mean()),**stats,
                       paired_error=error["mean"],error_se=error["se"],error_lo95=error["lo95"],error_hi95=error["hi95"],
                       winner={-1:"A",0:"tie",1:"B"}[win],realized_regret=regret,
                       material_error=(None if regret is None else int(regret>=.0001)),positions=gap.size,blocks=80)
            # The source MLX report reduces clipped FP32 row scores in FP32.
            row["fp32_meanA_minus_meanB"]=(float(A.astype(np.float32).mean())-float(B.astype(np.float32).mean())
                                            if method.startswith("mlx") else "")
            row["split_tie_rows"]=sum(int(r["cut_chosen"]) < int(r["cut_count"]) for r in data)
            row["tie_delta_lo"]=float(np.mean([float(r["tie_delta_lo"]) for r in data]))
            row["tie_delta_hi"]=float(np.mean([float(r["tie_delta_hi"]) for r in data]))
            table.append(row)
            for c in range(10):
                cases.append(dict(vocab=vocab,method=method,case=c,A=A[c].mean(),B=B[c].mean(),
                                  gap=gap[c].mean(),paired_error=(gap[c]-reference[c]).mean()))
    csv_out(out/"summary.csv",table)
    csv_out(out/"cases.csv",cases)


def score(cache, out):
    archived = load_metadata(cache,None)
    with (out/"ranges.csv").open(encoding="utf-8",newline="") as f:
        records = list(csv.DictReader(f))
    index = {(int(r["case"]),int(r["stratum"]),int(r["block"]),r["source"]):r for r in records}
    expected = {(c,s,b,src) for c,s,b,_ in blocks() for src in SOURCES}
    if set(index) != expected or len(records) != len(expected):
        raise ValueError("roster disagrees with the locked sampling rule")
    results=[]
    for i,(c,s,b,j) in enumerate(blocks()):
        xs=[]
        for src in SOURCES:
            r=index[c,s,b,src]
            pos = j+(0 if src=="B" else 55)
            file_entry = archived[f"{SOURCES[src]}/wiki2_r{c}.f32"]
            if (int(r["first"]) != j or int(r["byte_start"])!=pos*4*WIDTH or int(r["byte_end"])!=(pos+BLOCK_ROWS)*4*WIDTH-1
                    or int(r["source_bytes"])!=file_entry["bytes"] or r["source_sha256"]!=file_entry["sha256"]):
                raise ValueError("byte coordinate mismatch")
            data = (cache/r["path"]).read_bytes()
            if sha(data) != r["sha256"]:
                raise ValueError(f"changed range: {r['path']}")
            xs.append(np.frombuffer(data,dtype="<f4").reshape(BLOCK_ROWS,WIDTH))
        for offset in range(BLOCK_ROWS):
            for vocab,width in [("valid",VALID),("full",WIDTH)]:
                for method,A,B,ties in score_row(*(x[offset,:width] for x in xs)):
                    results.append(dict(case=c,stratum=s,block=b,position=j+offset,vocab=vocab,
                                        method=method,A=A,B=B,gap=A-B,cut_count=ties[0],cut_chosen=ties[1],
                                        tie_delta_lo=ties[2],tie_delta_hi=ties[3]))
        if (i+1)%10 == 0:
            print(f"scored {i+1}/80 blocks",flush=True)
    csv_out(out/"rows.csv",results)
    summarize(out,results)
    audit = dict(protocol=LOCK,dataset_revision=REV,teacher="Qwen/Qwen3.8-Flash-Next",
                 valid_vocab=VALID,full_vocab=WIDTH,sources=SOURCES,windows=10,positions=640,
                 blocks=80,ranges=len(records),numeric_bytes=sum(int(r["byte_end"])-int(r["byte_start"])+1 for r in records),
                 ranges_sha256=sha((out/"ranges.csv").read_bytes()),
                 metadata_sha256={p.relative_to(cache/"metadata").as_posix():sha(p.read_bytes())
                                  for p in sorted((cache/"metadata").rglob("*.json"))},numpy=np.__version__)
    (out/"audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")


def published_dense_check(cache,out,hub):
    archived=load_metadata(cache,None)
    with (out/"rows.csv").open(encoding="utf8",newline="") as f:
        sample=list(csv.DictReader(f))
    rows=[r for r in sample if r["vocab"]=="valid" and r["method"]=="dense_fp64"]
    if len(rows)!=640:
        raise ValueError("expected 640 scored dense rows")
    report, losses = {}, {}
    for source,tag in (("A","xe"),("B","td")):
        name=f"results/kl-wiki2-{tag}.json"
        dst=cache/"publisher"/name
        raw=dst.read_bytes() if dst.exists() else fetch_small(f"{hub}/{DATA}/raw/{REV}/{name}")
        if len(raw)!=archived[name]["bytes"] or sha(raw)!=archived[name]["sha256"]:
            raise ValueError("publisher report digest mismatch")
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():
            dst.write_bytes(raw)
        document=json.loads(raw)
        cases={c["id"]:c for c in document["cases"]}
        if set(cases)!={f"wiki2_r{c}" for c in range(10)}:
            raise ValueError("unexpected scored case set")
        case_rows=[cases[f"wiki2_r{c}"] for c in range(10)]
        if any(x["positions"]!=list(range(2048)) for x in case_rows):
            raise ValueError("incomplete published dense population")
        losses[source]=np.asarray([x["position_kld"] for x in case_rows],dtype=float)
        if losses[source].shape!=(10,2048) or not np.isfinite(losses[source]).all():
            raise ValueError("missing publisher losses")
        errors=[]
        for r in rows:
            case=cases["wiki2_r"+r["case"]]
            j=int(r["position"])
            if case["positions"][j]!=j:
                raise ValueError("publisher position mismatch")
            errors.append(abs(float(r[source])-case["position_kld"][j]))
        report[source]=dict(publisher_file=name,sha256=sha(raw),positions=len(errors),
                            max_absolute_error=max(errors),mean_absolute_error=float(np.mean(errors)))
        if max(errors)>1e-12:
            raise ArithmeticError(f"published dense rows disagree for candidate {source}")
    (out/"publisher-check.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    population_analysis(sample, losses, out)


def population_analysis(sample, losses, out):
    """Post-hoc fixed-population difference estimates using externally known dense losses."""
    population=losses["A"]-losses["B"]
    known=float(population.mean())
    cases=[]
    for c in range(10):
        cases.append(dict(case=c,positions=2048,A=losses["A"][c].mean(),B=losses["B"][c].mean(),
                          gap=population[c].mean()))
    csv_out(out/"population-cases.csv",cases)
    selected=np.array([population[c,j:j+BLOCK_ROWS] for c,s,b,j in blocks()]).reshape(10,4,2,8)
    observed=design_summary(selected)
    adjusted=[]
    for vocab in ("valid","full"):
        for method in ("dense_fp64","llama_uint16","mlx_k512","mlx_k8192","mlx_k32768"):
            data=[r for r in sample if (r["vocab"],r["method"])==(vocab,method)]
            data.sort(key=lambda r: (int(r["case"]),int(r["stratum"]),int(r["block"]),int(r["position"])))
            gap=np.array([float(r["gap"]) for r in data]).reshape(10,4,2,8)
            exact=(vocab,method)==("valid","dense_fp64")
            stats=design_summary(gap-selected) if not exact else dict(mean=0.,se=0.,lo95=0.,hi95=0.)
            lo,hi=known+stats["lo95"],known+stats["hi95"]
            adjusted.append(dict(vocab=vocab,method=method,source="full published dense" if exact else "difference estimate",
                                 known_valid_dense_gap=known,measured_mean_gap=gap.mean(),correction=stats["mean"],
                                 adjusted_gap=known+stats["mean"],design_se=stats["se"],lo95=lo,hi95=hi,
                                 interval_order="B" if lo>0 else ("A" if hi<0 else "undecided")))
    csv_out(out/"population-estimates.csv",adjusted)
    # Every stratum has 64 known contiguous block means. The first draw is uniform
    # on [0,63]; skipping that index maps a second uniform [0,62] to the other 63.
    block=population.reshape(40,64,8).mean(axis=2)
    exact_variance=float((1-2/64)*block.var(axis=1,ddof=1).sum()/(2*40**2))
    rng=np.random.Generator(np.random.PCG64(20261207))
    n=10000
    i=rng.integers(0,64,(n,40)); j=rng.integers(0,63,(n,40)); j+=j>=i
    left,right=block[np.arange(40),i],block[np.arange(40),j]
    estimates=((left+right)/2).mean(axis=1)
    variances=(1-2/64)*((left-right)**2).sum(axis=1)/(4*40**2)
    ses=np.sqrt(variances)
    covered=np.abs(estimates-known)<=1.959963984540054*ses
    report=dict(positions=20480,A=float(losses["A"].mean()),B=float(losses["B"].mean()),
                true_gap=known,sampled_gap=observed["mean"],sampled_minus_true=observed["mean"]-known,
                sampled_design_se=observed["se"],sampled_lo95=observed["lo95"],sampled_hi95=observed["hi95"],
                sampled_interval_covers=bool(observed["lo95"]<=known<=observed["hi95"]),
                exact_design_se=float(np.sqrt(exact_variance)),
                simulation=dict(designation="post hoc, dense losses only",design="two uniform distinct blocks per stratum",
                                draws=n,seed=20261207,generator="NumPy PCG64",mean_estimate=float(estimates.mean()),
                                empirical_sd=float(estimates.std(ddof=1)),mean_design_se=float(ses.mean()),
                                mean_estimated_variance=float(variances.mean()),exact_design_variance=exact_variance,
                                coverage95=float(covered.mean()),coverage_count=int(covered.sum()),
                                opposite_sample_winner_count=int(np.count_nonzero(estimates*known<0))))
    (out/"population-calibration.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["fetch","score","check-publisher"])
    p.add_argument("--hub",default="https://huggingface.co")
    p.add_argument("--cache",type=Path,default=ROOT/"build/qwen-public-transfer")
    p.add_argument("--out",type=Path,default=ROOT/"results/rank-public-transfer")
    p.add_argument("--workers",type=int,default=6)
    args = p.parse_args()
    if args.mode=="fetch":
        collect(args.cache,args.out,args.hub.rstrip("/"),args.workers)
    elif args.mode=="score":
        score(args.cache,args.out)
    else:
        published_dense_check(args.cache,args.out,args.hub.rstrip("/"))
