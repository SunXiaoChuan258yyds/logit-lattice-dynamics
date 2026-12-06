"""A posteriori convex lower model for optimizing one finite target/error risk."""
import argparse
from pathlib import Path

import numpy as np
from joint_cert import joint_bounds
from joint_panel import origins, write_csv

U = 2.**-8
TAU = 2.**-134


def lower_envelope(lines, left, right):
    """Minimize the maximum of the affine minorants on a compact interval."""
    slopes, intercepts = np.asarray(lines).T
    i, j = np.triu_indices(len(lines),1)
    good = slopes[i]!=slopes[j]
    i, j = i[good], j[good]
    crossings = (intercepts[j]-intercepts[i])/(slopes[i]-slopes[j])
    points = np.r_[left,right,crossings[(crossings>left)&(crossings<right)]]
    vals = np.max(slopes[:,None]*points+intercepts[:,None],axis=0)
    which = int(np.argmin(vals))
    return float(points[which]),float(vals[which])


def optimize(z, p, rate, limit=32):
    centers=origins(z,p)
    low, high = float(z.min()), float(z.max())
    lines = [(0.,0.)]
    evaluated = []
    best = np.inf
    prespecified = [centers["weighted"],centers["first_order"],centers["midrange"]]
    for n in range(limit):
        point,lower = lower_envelope(lines,low,high)
        if n >= len(prespecified) and best-lower <= max(1e-9,1e-3*best):
            break
        if n < len(prespecified):
            point = prespecified[n]
        elif point in evaluated:
            # Additional supports elsewhere can close a relaxation gap at the best tested center.
            ordered = np.unique(np.r_[low,evaluated,high])
            if len(ordered)<2: break
            largest=int(np.argmax(np.diff(ordered)))
            point=float((ordered[largest]+ordered[largest+1])/2)
        t=U*np.abs(z-point)+TAU
        result=joint_bounds(p,t,rate)
        if result.upper < best:
            best, best_a = result.upper, point
        if n==0: weighted_lower, weighted_upper = result.lower, result.upper
        e=result.error
        shift=float(e.max())
        masses=p*np.exp(e-shift)
        norm=masses.sum()
        q=masses/norm
        log_z=shift + np.log(norm)
        divergence = q@e-log_z
        diff=q-(1-rate)*p
        diff[result.token]-=rate
        w=np.abs(diff)
        slope=U*float(w@np.sign(point-z))
        support=float(w@t-divergence)
        if support>result.upper+1e-10:
            raise ArithmeticError("Invalid dual witness")
        lines.append((slope,support-slope*point))
        evaluated.append(point)
    _,lower=lower_envelope(lines,low,high)
    if lower>best+1e-10:
        raise ArithmeticError("Invalid global bracket")
    return dict(selected=best_a,upper=best,lower=lower,
                weighted_lower=weighted_lower,weighted_upper=weighted_upper,evaluations=len(evaluated))


def run(path,dest,model):
    with np.load(path/f"joint-{model}.npz",allow_pickle=False) as f:
        zz, ids, positions=f["scores"],f["article_id"],f["position"]
    records=[]
    for row,doc,pos in zip(zz,ids,positions,strict=True):
        z=row.astype(float)
        p=np.exp(z-z.max());p/=p.sum()
        records.append(dict(model=model,article=str(doc),position=int(pos),rate=.01,**optimize(z,p,.01)))
    dest.mkdir(exist_ok=True,parents=True)
    write_csv(dest/f"{model}-optimized.csv.gz",records)
    print(model,len(records),np.mean([row["upper"] for row in records]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",required=True,type=Path)
    parser.add_argument("--model",required=True)
    parser.add_argument("--dest",default=Path("results/joint"),type=Path)
    args=parser.parse_args()
    run(args.cache,args.dest,args.model)
