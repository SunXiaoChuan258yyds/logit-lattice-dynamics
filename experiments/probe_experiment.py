"""Decode a scalar probe, forecast from clean logits, and score fresh phase draws."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WIDTHS = (.25, 2., 4., 8.)
LABELS = ("A", "B", "C", "D", "E")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with gzip.open(path, "rt", encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def decode(probes):
    # E log Z for marginal p=.5: common (ln9+ln27)/2, independent
    # (ln9+2ln18+ln27)/4. The common value is smaller.
    threshold = (.75*np.log(9)+.50*np.log(18)+.75*np.log(27))/2
    parents = list(range(8))
    for i,j,_,loss,_ in probes:
        if i < j and loss < threshold:
            old = parents[j]
            parents = [parents[i] if k == old else k for k in parents]
    names = sorted(set(parents))
    layout = np.asarray([names.index(k) for k in parents])
    if any((loss < threshold) != (layout[i] == layout[j])
           for i,j,_,loss,_ in probes if i < j):
        raise ValueError("Inconsistent partition decisions")
    return layout


def probes_and_decode():
    from probe_operator import query_pairs
    observations, layouts = [], []
    for m,label in enumerate(LABELS):
        probes = query_pairs(m, np.random.default_rng(92801+m))
        layouts.append(decode(probes))
        observations.extend(dict(engine=label, i=i, j=j, n=n, loss=loss, se=se)
                            for i,j,n,loss,se in probes)
    return observations, layouts


def phase_points(layout, scramble_seed, n=4096):
    from scipy.stats import qmc
    n_groups = int(max(layout))+1
    base = qmc.Sobol(n_groups, scramble=True, seed=scramble_seed).random_base2(12)
    assigned = base[:,layout]
    # Independently randomize which physical lanes receive each latent group.
    perm = np.argsort(np.random.default_rng(scramble_seed+545).random((n,8)),axis=1)
    randomized = np.take_along_axis(assigned,perm,axis=1)
    return assigned,randomized


def predict_one(z,h,phase_sets):
    scale = z.max()
    a = z/h
    floor = np.floor(a)
    crosses = 1.0-(a-floor)
    low = np.exp(h*floor-scale)
    delta = np.expm1(h)*low
    logz = np.log(np.exp(z-scale).sum())
    annealed = np.log(np.sum(low+delta*(a-floor)))-logz
    values = np.full((len(phase_sets),4096), low.sum())
    for lane in range(8):
        loc = np.argsort(crosses[lane::8])
        cuts = crosses[lane::8][loc]
        inc = np.r_[0.,np.cumsum(delta[lane::8][loc])]
        for idx,points in enumerate(phase_sets):
            values[idx] += inc[np.searchsorted(cuts,points[:,lane],side="right")]
    return np.log(values).mean(axis=1)-logz, annealed


def run(args):
    start = time.monotonic()
    folder = ROOT / ("forecasts" if args.stage=="predict" else "results") / "coupling"
    if (folder/(args.name+".csv.gz")).exists():
        raise FileExistsError(f"Existing run in {folder}")
    if args.stage=="predict":
        obs, layouts = probes_and_decode()
        if not (folder/"probes.csv.gz").exists():
            write_csv(folder/"probes.csv.gz",obs)
        points = []
        for idx,layout in enumerate(layouts):
            points.extend(phase_points(layout,77403+idx))
    else:
        from probe_operator import observe
        frozen = read_csv(ROOT/"forecasts/coupling"/(args.name+".csv.gz"))
        if not frozen:
            raise ValueError("Missing forecasts")
        rng = np.random.default_rng(131413 + int(args.name[:-1]))
    with np.load(args.rows,allow_pickle=False) as data:
        rows = []
        for d,doc in enumerate(data["docs"]):
            # npz does not memoize array accesses; load score matrix only once.
            if d == 0:
                all_scores, targets = data["scores"], data["targets"]
            for j,z0 in enumerate(all_scores[d]):
                z = z0.astype(np.float64)
                y = targets[d,j]
                digest = hashlib.sha256(z0.tobytes()).hexdigest()
                for h in WIDTHS:
                    if args.stage=="predict":
                        prediction, upper = predict_one(z,h,points)
                    for m,label in enumerate(LABELS):
                        row = dict(model=args.name,doc=str(doc),position=8*(j+1),
                                   engine=label,h=h,row_sha=digest)
                        if args.stage=="predict":
                            row.update(pred=prediction[2*m],size=prediction[2*m+1],
                                       annealed=upper,zero=0.)
                        else:
                            prev = frozen[len(rows)]
                            assert all(str(v)==prev[k] for k,v in row.items())
                            samples = observe(z,y,h,m,rng)
                            for r,(mean,raw) in enumerate(samples):
                                row["rep"+str(r)] = mean
                                row["raw"+str(r)] = raw
                        rows.append(row)
    write_csv(folder/(args.name+".csv.gz"),rows)
    print(args.stage,args.name,len(rows),round(time.monotonic()-start,2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("predict","reveal"))
    parser.add_argument("name",choices=("14m","70m"))
    parser.add_argument("--rows",type=Path,required=True)
    run(parser.parse_args())
