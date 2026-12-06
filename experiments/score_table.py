"""Score committed table-LM checkpoints from the row-level states and document transition counts."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from table import ROOT, K, GRIDS, SEEDS, STEPS, gap_parameters, readout, target, write_json


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        out = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def oracle(truth, endpoint):
    weights = endpoint.ravel()
    observed = truth.ravel()
    keep = weights > 0
    slope = observed[keep] / weights[keep]
    order = np.argsort(slope)
    cumulative = np.cumsum(weights[keep][order])
    # The weighted median minimizes absolute gap errors over all possible common response fractions.
    return np.clip(slope[order][np.searchsorted(cumulative, cumulative[-1]/2)], 0, 1)


def ci(x):
    return [float(a) for a in np.quantile(x, [.025,.975])]


def main(corpus, dest):
    locked = json.loads((ROOT/"forecasts"/corpus/"table.json").read_text(encoding="utf8"))
    actual = ROOT/"results"/"table"/corpus
    outdir = dest/corpus
    outdir.mkdir(parents=True, exist_ok=True)
    pi = target(np.asarray(locked["train_counts"]))
    with np.load(actual/"states.npz") as archive:
        states, documents = archive["states"], archive["doc_counts"]
        assert tuple(archive["seeds"]) == SEEDS and tuple(archive["steps"]) == STEPS
        assert tuple(archive["widths"]) == GRIDS
    rng = np.random.default_rng(61844)
    B, ns, nd = 2000, len(SEEDS), len(documents)
    wd = rng.multinomial(nd, np.full(nd, 1/nd), size=B)
    ws = rng.multinomial(ns, np.full(ns, 1/ns), size=B)/ns
    lengths = documents.sum(axis=(1,2))
    metrics, gaps, errors = [], [], []
    gap_errors = []
    for hi,h in enumerate(GRIDS):
        if h in (8.,16.):
            order, _, terminal = gap_parameters(pi,h)
        for ti,t in enumerate(STEPS):
            state = states[hi,:,ti,:,:]
            nll = readout(state,h)
            num = np.einsum("smij,dij->smd",nll, documents, optimize=True)
            avg = num.sum(axis=2)/lengths.sum()
            doc_draw = (num @ wd.T) / (wd @ lengths)
            for j,name in enumerate(("draw","ensemble","clean")):
                means = avg[:,j]
                both = np.einsum("bs,sb->b",ws,doc_draw[:,j])
                lo,up = ci(both)
                dlo,dup = ci(doc_draw[:,j].mean(axis=0))
                slo,sup = ci(ws @ means)
                metrics.append(dict(h=h,step=t,metric=name,mean=float(means.mean()),lo=lo,hi=up,
                                    doc_lo=dlo,doc_hi=dup,seed_lo=slo,seed_hi=sup))
            if h not in (8.,16.):
                continue
            prediction = locked["predictions"][str(h)][str(t)]
            predicted_gap = np.array(prediction["gaps"])
            true_gap = -np.diff(np.take_along_axis(state,order[None,:,:],axis=2),axis=2)
            per_seed = []
            for i,seed in enumerate(SEEDS):
                common=oracle(true_gap[i],terminal)*terminal
                err=[np.abs(x-true_gap[i]).mean() for x in (predicted_gap,common,0.,terminal)]
                per_seed.append(err)
                errors.append(dict(h=h,step=t,seed=seed,rank_clock=err[0],oracle=err[1],
                                   zero=err[2],equilibrium=err[3]))
            gap_errors.append(per_seed)
            for k in range(K-1):
                gaps.append(dict(h=h, step=t,rank=k+1,true_gap=true_gap[:,:,k].mean(),
                                 predicted=predicted_gap[:,k].mean()))
    mae = np.asarray(gap_errors).mean(axis=0)
    improvement = 1-mae[:,0].mean()/mae[:,1].mean()
    ratio_draw = 1-(ws @ mae[:,0])/(ws @ mae[:,1])
    observations = {(c["h"],c["step"],c["metric"]):c for c in metrics}
    initial=np.log(K)
    results = dict(ordered_gaps_mae=mae.mean(axis=0).tolist(),
        comparator_order=["rank-sensitive","test-oracle common fraction","zero gap","equilibrium"],
        improvement=float(improvement), improvement_ci=ci(ratio_draw),
        gap_pass=bool(improvement>.20 and ci(ratio_draw)[0]>.20),
        coarse_draw_pass=bool(observations[16.,1024,"draw"]["lo"]>initial+.02),
        coarse_ensemble_pass=bool(observations[16.,1024,"ensemble"]["hi"]<initial-.02),
        fine_pass=bool(max(observations[.25,1024,metric]["hi"] for metric in ("draw","ensemble"))<initial),
        n_documents=nd, n_phase_seeds=ns, bootstrap_samples=B, initial=float(initial))
    results["passes"] = all(results[key] for key in ("gap_pass","coarse_draw_pass","coarse_ensemble_pass","fine_pass"))
    write_json(outdir/"decision.json", results)
    write_rows(outdir/"losses.csv", metrics)
    write_rows(outdir/"gaps.csv",gaps)
    write_rows(outdir/"errors.csv",errors)
    print(corpus, json.dumps(results, separators=(",",":")))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",choices=("brown","movie_reviews"))
    parser.add_argument("--out",type=Path,default=ROOT/"tables")
    args=parser.parse_args()
    main(args.corpus, args.out)
