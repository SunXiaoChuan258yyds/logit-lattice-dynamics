"""Compare held-out sampled one-step word losses with each sealed forecast and its controls."""
import json
from pathlib import Path
import numpy as np
from onset import ROOT, WIDTHS
from table import write_json


def main(out):
    lock=json.loads((ROOT/"forecasts/onset.json").read_text(encoding="utf8"))
    raw=np.load(ROOT/"results/onset/measurements.npz")
    y=raw["sampled"]
    n=raw["length"]
    # The locked implementation used a single-cell extrapolation at every width.
    # Its domain check failed for part of h=1. Keep that original column and use
    # the independently integrated, unrestricted grid for the numerical audit.
    proxy=raw["integrated"]
    with np.load(ROOT/"results/onset/integral-audit.npz") as audit:
        theory=audit["exact"]
        np.testing.assert_array_equal(n, audit["length"])
    actual=np.average(y,axis=1,weights=n)
    rng=np.random.default_rng(182771)
    ns,nd,_=y.shape
    ds=rng.multinomial(nd,np.full(nd,1/nd),size=2000)
    ss=rng.multinomial(ns,np.full(ns,1/ns),size=2000)/ns
    dw=ds*n/(ds@n)[:,None]
    by_doc=np.einsum("bd,sdk->bsk",dw,y,optimize=True)
    bounds=lambda a:np.quantile(a,[.025,.975],axis=0).T.tolist()
    pair=lambda a:np.einsum("bs,bsk->bk",ss,a)
    full_ci=bounds(pair(by_doc))
    score={}
    for name in ("curve","clean","fisher","secant"):
        f=np.array([x[name] for x in lock["forecasts"]])
        if f.ndim==1:f=np.repeat(f[:,None],len(lock["grid"]),axis=1)
        err=np.abs(f-actual)
        score[name]=dict(mae=float(err[:,:len(WIDTHS)].mean()), forecast=f.mean(axis=0).tolist())
    gains={k:1-score["curve"]["mae"]/score[k]["mae"] for k in ("clean","fisher","secant")}
    # The bracket is verified from directly sampled losses, independently of the audit.
    meta=json.loads((ROOT/"results/onset/metadata.json").read_text(encoding="utf8"))
    admissible=meta["max_span"]<=min(lock["grid"])
    outdata=dict(grid=lock["grid"],calibration_crossover=lock["root"],mean=actual.mean(0).tolist(),
        crossed95=full_ci,document95=bounds(by_doc.mean(1)),seed95=bounds(ss@actual),
        integrated_mean=np.average(theory,axis=1,weights=n).mean(0).tolist(),
        original_single_cell_proxy=np.average(proxy,axis=1,weights=n).mean(0).tolist(),
        max_cell_mean_mc_error=float(np.abs(np.average(y-theory,axis=1,weights=n).mean(0)).max()),
        scores=score, improvement=gains, largest_span=meta["max_span"],single_cell=bool(admissible),
        pass_bracket=bool(full_ci[-2][1]<0<full_ci[-1][0]), pass_baselines=bool(min(gains["clean"],gains["fisher"])>.2))
    write_json(out,outdata)
    print("Reuters threshold",lock["root"],"bracket",outdata["mean"][-2:],"MAE",{k:round(v["mae"],6) for k,v in score.items()})


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"tables/onset.json")
    main(parser.parse_args().out)
