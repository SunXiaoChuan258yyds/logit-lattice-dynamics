"""Exact three-class witness and independent finite checks; no corpus or checkpoint needed."""
from fractions import Fraction as F
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from shared_model import phase_average, response_matrix, softmax


def exact_circulant():
    v = [list(map(F,r)) for r in ((1,1,1),(2,1,1),(2,2,1),(2,2,2))]
    v = [[a/sum(row) for a in row] for row in v]
    J = [[v[j+1][i]-v[j][i] for j in range(3)] for i in range(3)]
    A = [[sum(J[(i-k)%3][(j-k)%3] for k in range(3))/3 for j in range(3)] for i in range(3)]
    assert A[0] == [F(3,20),-F(1,12),-F(1,15)]
    real = A[0][0]-(A[0][1]+A[0][2])/2
    im2 = 3*((A[0][1]-A[0][2])/2)**2
    assert real==F(9,40) and im2==F(3,120**2)


def enumerate_phases(z, h):
    out = []
    for row in z:
        edges = np.unique(np.append((1-(row/h)%1), [0,1]))
        u = (edges[1:]+edges[:-1])/2
        out.append(np.diff(edges) @ softmax(h*np.floor(row[None]/h + u[:,None])))
    return np.stack(out)


def main():
    exact_circulant()
    rng=np.random.default_rng(33123)
    for h, scale in itertools.product([.3,2,8],[.1,1,3]):
        x=rng.normal(size=(21,9))
        w=rng.normal(size=(9,7))*scale
        v=rng.normal(size=w.shape)*scale
        z=x@w
        q,J=phase_average(z,h,True)
        assert np.max(np.abs(q-enumerate_phases(z,h))) < 1e-12
        B=np.eye(7)-h*J
        assert B.min()>-1e-12 and np.max(abs(B.sum(1)-1))<1e-12 and np.max(abs(B.sum(2)-1))<1e-12
        delta=x.T@(q-enumerate_phases(x@v,h))/len(x)
        L=np.linalg.norm(x,2)**2/len(x)
        assert np.sum(delta*(w-v))+1e-12 >= h/(2*L)*np.sum(delta*delta)
        direct=(x.T@(enumerate_phases(z+1e-7*x@v,h)-enumerate_phases(z-1e-7*x@v,h))/(2e-7*len(x)))
        assert np.abs((response_matrix(x,J)@v.ravel()).reshape(w.shape)-direct).max()<2e-8
    print("Exact complex eigenvalues and independent phase-integration, sharing, and cocoercivity checks passed.")


def check_measurements():
    root=Path(__file__).resolve().parents[1]
    prediction=np.load(root/"forecasts/shared/predictions.npz")
    observed=np.load(root/"results/shared/measurements.npz")
    summary=json.loads((root/"results/shared/scores.json").read_text())
    meta=json.loads((root/"forecasts/shared/manifest.json").read_text())
    evaluation=json.loads((root/"results/shared/manifest.json").read_text())
    for source in ("brown","movie_reviews"):
        train=meta["training_documents"][source]
        test=evaluation["validation_documents"][source]
        assert len(set(train))==96 and len(set(test))==48 and not set(train)&set(test)
    for h in (2,8):
        for j,source in enumerate(("brown","movie_reviews")):
            x=observed["X_valid"][j*192:(j+1)*192]
            paths=observed[f"h{h}_branches"]
            direction=prediction[f"h{h}_full"][0]
            d0=x@direction
            per={k:np.zeros((8,48)) for k in ("full","factorized","best_common")}
            for seed in range(8):
                for t in (2,3,4):
                    z=x@((paths[seed,t,0]-paths[seed,t,1])/2)
                    fitted=np.clip(np.vdot(z,d0)/np.vdot(d0,d0),0,1)
                    for k in per:
                        expected=fitted*d0 if k=="best_common" else x@prediction[f"h{h}_{k}"][t]
                        per[k][seed]+=np.square(expected-z).reshape(48,4*7).mean(1)/3
            cell=summary["cells"][f"{source}/h{h}"]
            rng=np.random.default_rng(83017)
            si=rng.choice(8,(4000,8)); di=rng.choice(48,(4000,48))
            for k,e in per.items():
                measured=cell["methods"][k]
                assert abs(np.sqrt(e.mean())-measured["rmse"])<1e-12
                if k=="full":continue
                draws=[1-np.sqrt(per["full"][np.ix_(a,b)].mean()/e[np.ix_(a,b)].mean()) for a,b in zip(si,di)]
                assert np.max(abs(np.quantile(draws,[.025,.975])-measured["crossed95"]))<1e-11
            print(f"Verified primary RMSE, oracle and paired intervals: {source}, h={h}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements",action="store_true")
    args=parser.parse_args()
    main()
    if args.measurements:
        check_measurements()
