"""Score every registered cross-third triple using the previously sealed teacher packets."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, product
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY))
import readers as r

REGISTRATION = "e71aea52468ca5da01c16a133e65a9ead1cf739f"
STRATA = ("early","middle","late")
POINTS = ("midpoint","matched_qeval")
METHODS = (*POINTS,*r.CERTS)
GROUP_SIZE = {"smol135":10,"qwen05":8}
OVERLAP_TOL = 1e-10


def frame(family):
    k = GROUP_SIZE[family]
    return {label:[f"block-{j:02d}" for j in range(i*k,(i+1)*k-3)] for i,label in enumerate(STRATA)}


def panel(folder, family, groups, n, v, rows_hash):
    path = folder/"manifest.json"
    manifest = r.read(path)
    candidates = manifest["candidates"]
    expected = {name:(label,int(name[6:])) for label,ids in groups.items() for name in ids}
    r.require(manifest["registration"]==REGISTRATION and manifest["family"]==family and
              manifest["rows_sha256"]==rows_hash and set(candidates)==set(expected), "Census roster differs")
    live = {}
    models = {}
    for name,(label,start) in expected.items():
        item = candidates[name]
        r.require((item["stratum"],item["start"])==(label,start) and item["status"] in ("ok","failed"), "Incorrect registered slot")
        if item["status"] != "ok":
            continue
        path_array = folder/(name+".npy")
        r.require(item["file"]==path_array.name and item["sha256"]==manifest["array_sha256"][name]==r.digest(path_array),
                  "Candidate capture SHA differs")
        x = np.load(path_array, mmap_mode="r",allow_pickle=False)
        r.require(x.shape==(n,v) and x.dtype.str=="<f4" and all(np.isfinite(row).all() for row in x),
                  "Candidate capture array differs")
        live[name] = x
        models[name] = item["model_sha256"]
    r.require(set(live)==set(manifest["array_sha256"]), "Candidate capture roster differs")
    slots = {name:{k:candidates[name][k] for k in ("status","stratum","start")} for name in expected}
    return live,slots,models,manifest["array_sha256"],r.digest(path)


def topk_heads(folder, doc, n, v, b, rows_sha, receipt, runtime):
    torch,api = runtime
    path = folder/f"{doc}.q{b}"
    k = r.topk_width(v,b)
    r.require(receipt==dict(bytes=path.stat().st_size,sha256=r.digest(path),k=k), "Qeval packet differs")
    heads = []
    with path.open("rb") as f:
        r.require(f.read(r.WIRE.size)==r.document_header(f"SCQ{b}".encode(),n,v,rows_sha,doc), "Qeval header differs")
        for _ in range(n):
            values = [np.frombuffer(f.read(k*8),dtype="<i8").copy(), np.frombuffer(f.read(k*4),dtype="<f4").copy(),
                      np.frombuffer(f.read(4),dtype="<f4").copy().reshape(())]
            heads.append(api["CachedPosition"](*[torch.from_numpy(x).unsqueeze(0) for x in values]))
        r.require(not f.read(1), "Trailing qeval bytes")
    return heads


def prepared(arr, i, torch):
    data = {}
    for name,x in arr.items():
        z = x[i].astype(float)
        data[name] = (z,r.normalized(z),r.certified_softmax(z)[2],
                      torch.from_numpy(x[i].copy()).unsqueeze(0).log_softmax(-1))
    return data


def row_results(box, codes, b, scale, head, api, data, oriented_pairs, executor):
    if box.lo is None:
        mass = np.full(len(codes),1/len(codes))
    else:
        lo,hi = r.weight_table(scale,b)
        mass = lo[codes]+hi[codes]
        mass /= mass.sum()
    mid,qeval,single = {},{},{}
    for k,(z,lp,partition,torch_lp) in data.items():
        mid[k] = -float(np.sum(mass*lp))
        qeval[k] = float(api["topk_kl"](head,torch_lp)[0].item())
        single[k] = (math.nextafter(partition[0]-box.upper(z),r.NINF),
                     math.nextafter(partition[1]+box.upper(-z),r.PINF))
    def contrast(pair):
        a,c = pair
        z,_,za,_ = data[a]
        y,_,zc,_ = data[c]
        lo,hi = r.pair_from_parts(box,*r.contrast_with_partitions(z,y,za,zc))
        if a>c:
            return (c+"/"+a,(-hi,-lo))
        return (a+"/"+c,(lo,hi))
    return dict(midpoint=mid,matched_qeval=qeval,single_ce=single,paired=dict(executor.map(contrast,oriented_pairs)))


def aggregate(rows, native_bytes, topk_bytes):
    def combine(key,function):
        return {name:function([row[key][name] for row in rows]) for name in rows[0][key]}
    p = {key:combine(key,r.mean) for key in POINTS}
    single = combine("single_ce",r.intervals)
    pair = combine("paired",r.intervals)
    sep = {}
    for key in pair:
        a,c = key.split("/")
        sep[key] = [math.nextafter(single[a][0]-single[c][1],r.NINF),
                    math.nextafter(single[a][1]-single[c][0],r.PINF)]
    r.require(all(math.isfinite(t) for x in p.values() for t in x.values()), "Nonfinite point score")
    r.require(all(math.isfinite(lo) and math.isfinite(hi) and lo<=hi for use in (single,pair,sep) for lo,hi in use.values()),
              "Invalid risk interval")
    return dict(points=p,single_ce=single,paired=pair,separate=sep,native_bytes=native_bytes,topk_bytes=topk_bytes)


def oriented(bounds, a, b):
    if a<b:
        return bounds[f"{a}/{b}"]
    lo,hi = bounds[f"{b}/{a}"]
    return [-hi,-lo]


def choose(t, ids):
    by_label = dict(zip(STRATA,ids))
    # The initial method breaks exact ties by the role strings early, late, middle.
    picks = {m:min(r.NAMES,key=lambda s:(t["points"][m][by_label[s]],s)) for m in POINTS}
    anchor = picks["midpoint"]
    for method in ("separate","paired"):
        bounds = {f"{a}/{c}":oriented(t[method],by_label[a],by_label[c]) for a,c in combinations(r.NAMES,2)}
        picks[method],upper = r.select(r.NAMES,bounds,anchor)
        if method=="paired":
            picks["anchored_midpoint"] = anchor if upper[anchor]<=r.GAMMA else None
    return {k:None if v is None else by_label[v] for k,v in picks.items()}


def menu_results(groups, live, tiers):
    out = {}
    for ids in product(*[groups[k] for k in STRATA]):
        ok = all(k in live for k in ids)
        picks = {b:(choose(t,ids) if ok else dict.fromkeys(METHODS)) for b,t in tiers.items()}
        first = {m:next((b for b in r.WIDTHS if picks[str(b)][m] is not None),None) for m in r.CERTS}
        out["/".join(ids)] = dict(names=list(ids),status="ok" if ok else "failed",picks=picks,first_bits=first)
    return out


def overlap(family, tiers, menus, cap_hashes, model_hashes):
    folder = STUDY/"records"
    src = folder/(family+"-forecast.json")
    prev = r.read(src)
    expected = r.read(HERE/"disclosure.json")["packet_only_forecasts_present"][family]
    r.require(r.digest(src)==expected, "Previously sealed forecast differs")
    ids = {label:f"block-{run[0]:02d}" for label,run in r.read(folder/"menu-lock.json")["runs"][family].items()}
    cap = r.read(folder/family/"candidates-capture.json")
    for label,k in ids.items():
        r.require(cap_hashes[k]==prev["candidate_sha256"][label] and model_hashes[k]==cap["candidates"][label]["model_sha256"],
                  "Overlap model or capture has changed")
    menu = menus["/".join(ids[s] for s in STRATA)]
    diffs = defaultdict(list)
    for b,t in tiers.items():
        old = prev["scopes"]["all"]["tiers"][b]
        old_menu = old["menus"]["all"]["picks"]
        for m in METHODS:
            r.require(menu["picks"][b][m]==ids.get(old_menu[m]), f"Overlap decision differs: {m}, {b}")
        for m in r.CERTS:
            r.require(menu["first_bits"][m]==prev["scopes"]["all"]["stops"]["all"][m]["bits"],f"Overlap stopping differs: {m}")
        r.require(all(t[x]==old[x] for x in ("native_bytes","topk_bytes")), "Overlap price differs")
        for label,id_ in ids.items():
            for m in POINTS:
                diffs[m].append(abs(t["points"][m][id_]-old["points"][m][label]))
            diffs["single_ce"].extend(abs(x-y) for x,y in zip(t["single_ce"][id_],old["single_ce"][label]))
        for a,c in combinations(r.NAMES,2):
            for m in ("paired","separate"):
                current = oriented(t[m],ids[a],ids[c])
                diffs[m].extend(abs(x-y) for x,y in zip(current,old[m][f"{a}/{c}"]))
    maximum = {m:max(d) for m,d in diffs.items()}
    r.require(max(maximum.values())<=OVERLAP_TOL,"Overlap result differs beyond tolerance")
    return dict(names=ids,forecast_sha256=expected,picks_all_match=True,first_bits_all_match=True,
                capture_weights_all_match=True,byte_costs_all_match=True,
                max_absolute_difference=maximum,absolute_tolerance=OVERLAP_TOL)


def forecast(work, family, workers):
    base = work/family
    folder = work/"census"/family
    v,rows,docs,rows_hash = r.identity(base,family)
    groups = frame(family)
    r.require(r.digest(folder/"rows.json")==rows_hash, "Census and original rows differ")
    live,slots,models,cap_hashes,cap_manifest = panel(folder,family,groups,len(rows),v,rows_hash)
    directory = base/"packets"
    packet_manifest = directory/"packets.json"
    frozen = r.read(STUDY/"records/packet-lock.json")["families"][family]
    manifest = r.read(packet_manifest)
    r.require(frozen["rows_sha256"]==manifest["rows_sha256"]==rows_hash and manifest["family"]==family and
              r.digest(packet_manifest)==frozen["packet_manifest_sha256"] and manifest["docs"]==frozen["packet_contents"] and
              set(manifest["docs"])==set(docs) and manifest["qeval_sha256"]==r.digest(r.QEV), "Sealed packet differs")
    pairs = [(a,c) for l,h in combinations(r.NAMES,2) for a in groups[l] for c in groups[h] if a in live and c in live]
    n = len(rows)
    native = {b:[None]*n for b in r.WIDTHS}
    runtime = r.qeval(r.QEV)
    torch,api = runtime
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for doc,ix in docs.items():
            prepared_rows = [prepared(live,i,torch) for i in ix]
            entry = manifest["docs"][doc]
            for b,heads,codes in r.native_rows(directory,doc,len(ix),v,rows_hash,entry["native"]):
                topk = topk_heads(directory,doc,len(ix),v,b,rows_hash,entry["topk"][str(b)],runtime)
                for j,i in enumerate(ix):
                    scale = float(heads[j][0])
                    box = r.PeakBox(scale,codes[j],b)
                    native[b][i] = row_results(box,codes[j],b,scale,topk[j],api,prepared_rows[j],pairs,pool)
            print(f"{family} {doc} packet-only elapsed={time.perf_counter()-started:.1f}s",flush=True)
    tiers = {}
    for b in r.WIDTHS:
        entry = manifest["docs"].values()
        cap = sum(d["native"][str(b)]["bytes"] for d in entry)
        qcap = sum(d["topk"][str(b)]["bytes"] for d in entry)
        tiers[str(b)] = aggregate(native[b],cap,qcap)
    menus = menu_results(groups,live,tiers)
    same = overlap(family,tiers,menus,cap_hashes,models)
    count = dict(registered_candidates=len(slots),captured_candidates=len(live),registered_menus=len(menus),
                 successful_menus=sum(m["status"]=="ok" for m in menus.values()),cross_third_pairs_per_tier=len(pairs),
                 rows=n,tiers=len(r.WIDTHS),candidate_log_partition_enclosures=n*len(live),
                 teacher_boxes=n*len(r.WIDTHS),pair_row_intervals=n*len(r.WIDTHS)*len(pairs))
    return dict(family=family,registration=REGISTRATION,gamma=r.GAMMA,rows_sha256=rows_hash,
                packets_sha256=frozen["packet_manifest_sha256"],capture_manifest_sha256=cap_manifest,
                reader_sha256=r.digest(Path(__file__)),initial_reader_sha256=r.digest(Path(r.__file__)),
                candidate_sha256=cap_hashes,weight_sha256=models,candidates=slots,tiers=tiers,
                menus=menus,overlap=same,counts=count)


def compact_output(data):
    # Keep each finite-menu decision on one line so that the lock is readable and diffable.
    fields = dict(data)
    menus = fields.pop("menus")
    head = json.dumps(fields,sort_keys=True,indent=2,allow_nan=False)
    lines = [f'    "{key}": '+json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)
             for key,value in sorted(menus.items())]
    return (head[:-2]+',\n  "menus": {\n'+",\n".join(lines)+"\n  }\n}\n").encode()


def save_bytes(path, data):
    if path.exists():
        r.require(path.read_bytes()==data,f"Existing sealed result differs: {path}")
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as output:
        output.write(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family",choices=r.FAMILIES)
    p.add_argument("--work",type=Path,default=r.BASE/"selfrun-common-input")
    p.add_argument("--workers",type=int,default=4)
    a = p.parse_args()
    r.require(__debug__ and 1 <= a.workers <= 16,"Use ordinary Python with 1–16 worker threads")
    start = time.perf_counter()
    result = forecast(a.work,a.family,a.workers)
    raw = compact_output(result)
    r.require(json.loads(raw)==result,"Forecast serialization differs")
    path = a.work/"census"/a.family/"forecast.json"
    save_bytes(path,raw)
    save_bytes(HERE/"records"/f"{a.family}-forecast.json",raw)
    print(a.family,r.digest(path),len(raw),f"elapsed={time.perf_counter()-start:.2f}s",flush=True)


if __name__=="__main__":
    main()


