"""Emit teacher-only packets, then read independent candidate arrays and physical packets."""
import argparse
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

from inputs import FAMILIES, HERE, PUBS, WORK, read, save, sha
sys.path[:0] = [str(HERE.parent), str(HERE.parent/"census/qeval-certificate")]
import readers as r
import qeval_bounds as q
r.NAMES = PUBS


def inputs(folder, family):
    v, rows, docs, rows_sha = r.identity(folder,family,fixture=True)
    source = read(HERE/"inputs.json")
    assert list(docs) == [x["id"] for x in source["rows"]] and len(rows)==len(docs)==48
    assert all(len(ix)==1 for ix in docs.values())
    return v, rows, docs, rows_sha


def pack(family):
    folder = WORK/family
    inputs(folder,family)
    rec = read(folder/"teacher-first.json")
    save(folder/"teacher-capture.json",dict(rows_sha256=rec["rows_sha256"],array_sha256={"teacher":rec["first_logits_sha256"]}))
    if not (folder/"packets/packets.json").exists():
        r.pack(folder,family,r.ZIG,fixture=True)
    print("Packed",family,sha(folder/"packets/packets.json"),flush=True)


def blind(family):
    folder = WORK/family
    v,rows,docs,rows_sha = inputs(folder,family)
    packets = folder/"packets"
    manifest = read(packets/"packets.json")
    assert manifest["family"]==family and manifest["rows_sha256"]==rows_sha and manifest["qeval_sha256"]==sha(r.QEV)
    arr, hashes = r.checked_arrays(folder,PUBS,(len(rows),v),rows_sha,"candidates-capture.json")
    torch, api = r.qeval(r.QEV)
    support_avx = v in (49152,65536,151936) and torch.__version__=="2.6.0+cpu" and torch.backends.cpu.get_cpu_capability()=="AVX2"
    modes = ("offset","avx2") if support_avx else ("offset",)
    all_rows = {b:{} for b in r.WIDTHS}
    for doc,ix in docs.items():
        i, = ix
        data = {k:ar[i].astype(float) for k,ar in arr.items()}
        logs = {k:r.normalized(z) for k,z in data.items()}
        parts = {k:r.certified_softmax(z)[2] for k,z in data.items()}
        pairs = {(a,c):q.prepare_pair(arr[a][i],arr[c][i],parts[a],parts[c]) for a,c in combinations(PUBS,2)}
        entry = manifest["docs"][doc]
        for b,heads,codes in r.native_rows(packets,doc,1,v,rows_sha,entry["native"]):
            receipt = entry["topk"][str(b)]
            sparse = q.read_records(packets/f"{doc}.q{b}",rows_sha=rows_sha,doc=doc,n=1,v=v,bits=b,receipt=receipt)[0]
            sp = {}
            for mode in modes:
                box = q.physical(*sparse,v,mode)
                sp[mode] = {a+"/"+c:box.pair(t) for (a,c),t in pairs.items()}
            point, uniform = r.qeval_points(packets,doc,ix,v,b,rows_sha,receipt,arr,(torch,api))[0]
            mid,single,paired = r.native_scores(heads[0],codes[0],b,data,logs,parts)
            all_rows[b][i]=dict(midpoint=mid,single=single,paired=paired,matched_qeval=point,uniform_tail=uniform,sparse=sp)
    tiers = {}
    by_row = {}
    for b,records in all_rows.items():
        ix = list(range(len(rows)))
        result = r.scope_tier(records,ix,list(docs),manifest["docs"],b)
        result["menu"] = result.pop("menus")["all"]
        result["point_contrasts"]={m:{a+"/"+c:s[a]-s[c] for a,c in combinations(PUBS,2)} for m,s in result["points"].items()}
        result["sparse"] = {}
        for mode in ("offset","avx2"):
            if mode not in modes:
                result["sparse"][mode] = dict(status="unavailable",reason="Outside registered vocabulary or runtime contract")
                continue
            bounds = {a+"/"+c:r.intervals([records[i]["sparse"][mode][a+"/"+c] for i in ix]) for a,c in combinations(PUBS,2)}
            pick,upper = r.select(PUBS,bounds,result["menu"]["picks"]["matched_qeval"])
            result["sparse"][mode] = dict(status="conditional" if mode=="avx2" else "ok",bounds=bounds,pick=pick,upper=upper)
        tiers[str(b)] = result
        by_row[str(b)] = [dict(id=rows[i]["doc"],native={a+"/"+c:t for (a,c),t in rec["paired"].items()},
                              sparse=rec["sparse"]) for i,rec in sorted(records.items())]
    save(folder/"row-forecasts.json",by_row)
    return dict(tiers=tiers,row_forecasts_sha256=sha(folder/"row-forecasts.json"), packets_sha256=sha(packets/"packets.json"),
                reader_sha256=sha(Path(r.__file__)),sparse_reader_sha256=sha(Path(q.__file__)),
                forecast_script_sha256=sha(HERE/"forecast.py"), candidate_sha256=hashes,rows_sha256=rows_sha,
                width=v,torch=torch.__version__,capability=torch.backends.cpu.get_cpu_capability())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("pack","blind","lock"))
    p.add_argument("family",nargs="?",choices=FAMILIES)
    a=p.parse_args()
    if a.stage=="pack":
        pack(a.family)
    elif a.stage=="blind":
        save(WORK/a.family/"forecast.json",blind(a.family))
        print("Forecasted",a.family,flush=True)
    else:
        save(HERE/"forecasts.json",dict(inputs_sha256=sha(HERE/"inputs.json"),
                                         families={f:read(WORK/f/"forecast.json") for f in FAMILIES}))
