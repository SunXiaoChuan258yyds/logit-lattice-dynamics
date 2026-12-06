"""Recheck all held-out means and intervals via independently counted bootstrap multiplicities."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def check(folder):
    stats=json.loads((folder/"summary.json").read_text(encoding="utf8"))
    rng=np.random.default_rng(271828)
    counts=np.array([np.bincount(rng.choice(128,size=128),minlength=128) for _ in range(4000)])/128
    errors=[]
    def compare(data,saved):
        observed=(sum(data)/len(data), *np.percentile(counts@data,[2.5,97.5]))
        errors.extend(abs(x-saved[k]) for x,k in zip(observed,("mean","low","high")))
    panels=[]
    for name,model in stats["models"].items():
        doc_values=defaultdict(lambda:defaultdict(lambda:np.zeros(3)))
        nr=defaultdict(int)
        with gzip.open(folder/(name+".csv.gz"),"rt",encoding="utf8") as f:
            for row in csv.DictReader(f):
                doc,method=row["doc"],row["method"]
                doc_values[method][doc]+=np.array([float(row[k]) for k in ("ce","reference_ce","kl")])/16
                nr[doc,method]+=1
        if set(nr.values())!={16}:
            raise ValueError("Unexpected position count")
        raw={}
        for method,documents in doc_values.items():
            ordered=sorted(documents)
            if len(ordered)!=128:
                raise ValueError("Unexpected document count")
            panels.append(ordered)
            ce,ref,kl=np.array([documents[d] for d in ordered]).T
            raw[method]=ce
            tab=model["methods"][method]
            for v,k in [(ce,"ce"),(ce-ref,"excess"),(kl,"kl")]:
                compare(v,tab[k])
        for baseline,record in model["baseline_minus_learned"].items():
            compare(raw[baseline]-raw["learned"],record)
    if any(p!=panels[0] for p in panels) or max(errors)>1e-11:
        raise AssertionError("Independent recheck failed")
    print(f"{len(errors)} held-out values verified, maximum absolute deviation {max(errors):.3g}")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input",type=Path,default=Path(__file__).resolve().parents[1]/"results/origin")
    check(ap.parse_args().input)
