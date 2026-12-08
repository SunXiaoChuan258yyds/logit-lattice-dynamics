"""Conventional forward KL on original FP32 captures; NumPy only, no inference."""
import argparse
from fractions import Fraction
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import time
import zipfile

import numpy as np

from edges import ALL, IDS, PAIRS, TRIPLES, EdgeAudit, own_pairs

HERE = Path(__file__).resolve().parent
PANEL = HERE.parent
REPO = next(p for p in HERE.parents if (p / "experiments/market_sources.json").is_file())
DESIGNS = [("gum","GUM_speech_austria",41,22),("panel-02","panel-02",52,11),("panel-01","71123",50,13)]


def source_arrays(group, meta, gum_dir, archive, rows):
    data, records = [], []
    for i, name in enumerate(meta["names"]):
        if group == "gum":
            filename = name + ".npy"
            body = (gum_dir/filename).read_bytes()
            historical = json.loads((REPO/"results"/"market-corpus"/(name+".json")).read_bytes())["sha256"]
        else:
            filename = f"prospective/data/tiny-deployment/{group}/{name}.npy"
            body = archive.read(filename)
            manifest = REPO/"research/prospective-audit/tiny-deployment/raw-index.json"
            historical = json.loads(manifest.read_bytes())["files"][f"{group}/{name}.npy"]["sha256"]
        digest = hashlib.sha256(body).hexdigest()
        assert digest == meta["source_sha256"][i] == historical
        arr = np.load(io.BytesIO(body),allow_pickle=False)
        assert arr.dtype == np.dtype("<f4") and arr.shape == (len(meta["documents"]),meta["width"])
        chosen = arr[rows]
        assert np.isfinite(chosen).all()
        records.append({"file":filename,"bytes":len(body),"sha256":digest,"selected_rows_sha256":hashlib.sha256(chosen.tobytes()).hexdigest()})
        data.append(chosen)
    return np.asarray(data),records


def dense(data, width):
    n_models, n_rows, _ = data.shape
    values = []
    max_delta = 0
    tail = []
    for row in range(n_rows):
        logits = data[:,row,:width].astype(np.float64)
        maximum = logits.max(axis=1,keepdims=True)
        weights = np.exp(logits-maximum)
        totals = weights.sum(axis=1,keepdims=True)
        probabilities = weights/totals
        normalizer = maximum+np.log(totals)
        logs = (logits-maximum)-np.log(totals)
        table = []
        for t in range(n_models):
            line = []
            for a in range(n_models):
                direct = float(np.sum(probabilities[t]*(logs[t]-logs[a]),dtype=np.float64))
                alternate = float(np.sum(probabilities[t]*(logits[t]-logits[a]),dtype=np.float64) + (normalizer[a,0]-normalizer[t,0]))
                max_delta = max(max_delta,abs(direct-alternate))
                line.append(direct)
            table.append(line)
        values.append(table)
        if width == 248320:
            tail.append(probabilities[:,248070:].sum(axis=1).tolist())
    assert max_delta < 1e-11
    average = [[math.fsum(x[t][a] for x in values)/n_rows for a in range(n_models)] for t in range(n_models)]
    return average,max_delta,tail


def native(group,meta,rows):
    data = gzip.decompress((PANEL/(group+".f64.gz")).read_bytes())
    assert hashlib.sha256(data).hexdigest() == meta["ledger_sha256"]
    return [[sum((Fraction.from_float(struct.unpack_from("<d",data,8*(i*36+6*t+a))[0]) for i in rows),Fraction())/len(rows)
             for a in range(6)] for t in range(6)]


def summary(table, names, cell, menu, gamma, with_fixed_decision):
    e = EdgeAudit(table)
    def describe(c):
        pairs, full, vals = e.maxima(c)
        triple = max(vals[m] for m in TRIPLES)
        return {"max_pair":float(pairs),"max_triple":float(triple),"max_menu":float(full),
                "argmax_triples":[m for m in TRIPLES if vals[m]==triple],
                "all_pair_values":{str(m):float(vals[m]) for m in PAIRS},
                "passing_pairs":sum(x<=gamma for m,x in vals.items() if m in PAIRS) if with_fixed_decision else None}
    pair = max(e.threshold(cell,m) for m in own_pairs(menu))
    triple = e.threshold(cell,menu)
    out = {"table":[[float(x) for x in r] for r in table], "all_teachers":describe(ALL),
           "original_cell_all_menus":describe(cell), "original_cell":cell,"original_menu":menu,
           "restricted":{"pair":float(pair),"triple":float(triple),"difference":float(triple-pair),
                         "exact_pair":str(pair),"exact_triple":str(triple)}}
    if with_fixed_decision:
        sinks,edges,cycle = e.edges_at(cell,menu,gamma)
        out["restricted"]["at_0.0114"]={"passing_actions":[names[a] for a in sinks],"cycle":[names[a] for a in cycle],
            "outgoing":{names[a]:{"better":names[b],"teacher":names[t],"difference":float(d)} for a,(b,t,d) in edges.items()}}
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gum",type=Path,required=True,help="Directory containing the six GUM NPY files.")
    cli.add_argument("--tiny-zip",type=Path,required=True,help="Historical ZIP with prospective/data/tiny-deployment members.")
    args = cli.parse_args()
    start = time.perf_counter()
    cpu = time.process_time()
    valid = json.loads((REPO/"experiments/market_sources.json").read_bytes())["valid"]
    assert valid == 248070
    result = {}
    with zipfile.ZipFile(args.tiny_zip) as z:
        for group, unit, cell, menu in DESIGNS:
            meta = json.loads((PANEL/(group+".json")).read_bytes())
            rows = [i for i,x in enumerate(meta["documents"]) if group==unit or x==unit]
            assert len(rows) == {"gum":1,"panel-02":48,"panel-01":4}[group]
            data, files = source_arrays(group,meta,args.gum,z,rows)
            is_gum = group=="gum"
            native_table = native(group,meta,rows)
            res = {"group":group,"unit":unit,"rows_zero_based":rows,"names":meta["names"],"input_files":files,
                   "native":summary(native_table,meta["names"],cell,menu,Fraction(114,10000),is_gum),"dense":{}}
            for width in ([248320,valid] if is_gum else [32000]):
                table,delta,tail = dense(data,width)
                out = summary(table,meta["names"],cell,menu,.0114,is_gum)
                out["largest_two_formula_discrepancy"] = delta
                if tail:
                    out["probability_in_last_250_tokens"] = tail[0]
                res["dense"][str(width)] = out
            result[unit] = res
    result["archive_container"]={"name":args.tiny_zip.name,"bytes":args.tiny_zip.stat().st_size,"member_verification":"ZIP CRC and per-member historical SHA-256"}
    result["execution"]={"wall_seconds":time.perf_counter()-start,"process_cpu_seconds":time.process_time()-cpu,"new_model_forwards":0,
                         "source_bytes_hashed":sum(v["bytes"] for k in result if "input_files" in result[k] for v in result[k]["input_files"]),
                         "numpy":np.__version__}
    path = HERE/"dense-results.json"
    if path.exists():
        saved = json.loads(path.read_bytes())
        # Published sources and native values are exact. The two independent
        # float64 dense expressions can differ slightly across numeric libraries.
        def check(stored, rebuilt):
            if isinstance(stored, dict):
                assert stored.keys()==rebuilt.keys()
                for key in stored:
                    check(stored[key],rebuilt[key])
            elif isinstance(stored,list):
                assert len(stored)==len(rebuilt)
                for a,b in zip(stored,rebuilt):
                    check(a,b)
            elif isinstance(stored,float):
                assert abs(stored-rebuilt)<1e-11
            elif isinstance(stored,str) and stored!=rebuilt:
                assert abs(Fraction(stored)-Fraction(rebuilt))<Fraction(1,10**11)
            else:
                assert stored==rebuilt
        for _,unit,_,_ in DESIGNS:
            assert saved[unit]["native"] == result[unit]["native"]
            check(saved[unit],result[unit])
        assert saved["archive_container"]["bytes"] == result["archive_container"]["bytes"]
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for _,unit,_,_ in DESIGNS:
        print(unit,[(mode,q["all_teachers"]["max_pair"],q["all_teachers"]["max_triple"],q["restricted"]["pair"],q["restricted"]["triple"])
                    for mode,q in [("native",result[unit]["native"]),*result[unit]["dense"].items()]])
    print(result["execution"])


if __name__=="__main__":
    main()
