"""Check sealed response forecasts on unseen contexts from the archived features and hard forwards."""
import argparse
import json
from pathlib import Path

import numpy as np

import shared_model as sm

ROOT = Path(__file__).resolve().parents[1]
LOCK, RESULTS = ROOT/"forecasts/shared", ROOT/"results/shared"
PRIMARY = [sm.TIMES.index(t) for t in (4, 8, 16)]


def errors_by_document(pred, true):
    # phase seed, time, document, position, coordinate
    return ((pred-true)**2).reshape(true.shape[0], len(sm.TIMES), 48, 4, sm.K).mean(axis=(3,4))


def test_oracle(options, true):
    errors = np.stack([errors_by_document(a, true) for a in options])
    best = errors.mean(axis=3).argmin(axis=0)
    return np.take_along_axis(errors, best[None,:,:,None], axis=0)[0], best


def method_comparison(errors):
    rng = np.random.default_rng(83017)
    ns, _, nd = errors["full"].shape
    si = rng.integers(ns, size=(4000, ns))
    di = rng.integers(nd, size=(4000, nd))
    primary = {k: e[:,PRIMARY,:].mean(axis=1) for k,e in errors.items()}
    def bootstrap(e):
        return (e[si[:,:,None],di[:,None,:]].mean((1,2)), e.mean(1)[si].mean(1), e.mean(0)[di].mean(1))
    full = bootstrap(primary["full"])
    comparison = {}
    for m, e in primary.items():
        draws = bootstrap(e)
        score = {"rmse":float(np.sqrt(e.mean())), "horizon_rmse":np.sqrt(errors[m].mean((0,2))).tolist()}
        if m != "full":
            score["relative_improvement"] = float(1 - np.sqrt(primary["full"].mean()/e.mean()))
            for name, f, b in zip(("crossed95","phase95","document95"), full, draws):
                score[name] = np.quantile(1 - np.sqrt(f/b), [.025,.975]).tolist()
        comparison[m] = score
    return comparison


def local_options(x, w, direction, h, eta, ridge, L):
    _, jac = sm.phase_average(x @ w, h, True)
    for rate in sm.RATES:
        a = (1-eta*ridge)*np.eye(sm.K) - eta*rate*L*jac
        v = x @ direction
        values = []
        for step in range(sm.TIMES[-1]+1):
            if step in sm.TIMES:
                values.append(v.copy())
            v = np.einsum("nij,nj->ni", a, v)
        yield np.stack(values)


def ensemble_contrast(x, y, weights, h):
    vals = []
    for w in weights:
        p = sm.phase_average(x @ w, h)
        vals.append(-np.log(p[np.arange(len(y)), y]))
    return (vals[0]-vals[1])/2


def certificates(x, target, w, direction, h, cfg, exact):
    eta, ridge = cfg["eta"], cfg["ridge"]
    initial = x @ w / h
    order = lambda a: np.argsort(-(a-np.floor(a)), axis=1, kind="stable")
    base_jac = sm.phase_average(x @ w, h, True)[1]
    A = sm.response_matrix(x, base_jac) + ridge * np.eye(w.size)
    paths, errors, crossings = [], [], []
    for sign in (+1,-1):
        delta = sign*direction
        radius = 0.
        rs, es, cs = [], [], []
        for t in range(sm.TIMES[-1]+1):
            state = w + delta
            z = x @ state / h
            if t in sm.TIMES:
                idx = sm.TIMES.index(t)
                actual = exact[idx, 0 if sign==1 else 1]
                rs.append(radius)
                es.append(float(np.linalg.norm(actual-state)))
                crosses = np.any((np.floor(z)!=np.floor(initial)) | (order(z)!=order(initial)),axis=1)
                cs.append(float(crosses.mean()))
                if es[-1] > radius + 2e-10:
                    raise ArithmeticError(f"Broken mean-field bound at {t}")
            field = x.T @ (sm.phase_average(x@state,h)-target)/len(x) + ridge*state
            linear = (A @ delta.ravel()).reshape(w.shape)
            radius = (1-eta*ridge)*radius + eta*np.linalg.norm(field-linear)
            delta -= eta*linear
        paths.append(rs)
        errors.append(es)
        crossings.append(cs)
    return {"average_branch_bound":np.mean(paths,axis=0).tolist(),
            "average_branch_actual_error":np.mean(errors,axis=0).tolist(),
            "average_fraction_outside_starting_cells":np.mean(crossings,axis=0).tolist()}


def score(dest):
    locked = np.load(LOCK/"predictions.npz")
    data = np.load(RESULTS/"measurements.npz")
    meta = json.loads((LOCK/"manifest.json").read_text())["widths"]
    summary = {"times":sm.TIMES, "primary_times":[4,8,16], "cells":{}, "certificates":{}}
    for h in sm.WIDTHS:
        w, model = locked[f"w{h}"], locked[f"h{h}_full"]
        trajectories, exact = data[f"h{h}_branches"], data[f"h{h}_exact"]
        cfg = meta[str(h)]
        summary["certificates"][str(h)] = certificates(locked["X"], np.eye(sm.K)[locked["y"]],
                                                        w, model[0], h, cfg, exact)
        for ix, source in enumerate(("brown","movie_reviews")):
            select = slice(ix*48*4,(ix+1)*48*4)
            x, y = data["X_valid"][select], data["y_valid"][select]
            true = np.einsum("ni,stik->stnk", x, (trajectories[:,:,0]-trajectories[:,:,1])/2)
            forecast = lambda m: np.einsum("ni,tik->tnk", x, locked[f"h{h}_{m}"])
            errors = {m:errors_by_document(forecast(m), true) for m in ("full","factorized","fixed","linear")}
            init = x @ model[0]
            alpha = np.clip(np.einsum("stnk,nk->st",true,init)/np.sum(init**2),0,1)
            errors["best_common"] = errors_by_document(alpha[:,:,None,None]*init, true)
            errors["independent"], ri = test_oracle(local_options(x,w,model[0],h,cfg["eta"],cfg["ridge"],cfg["L"]),true)
            temps = [forecast(f"temp{j}") for j in range(len(sm.TEMPERATURES))]
            errors["softmax"], ti = test_oracle(temps,true)
            exact_delta = np.einsum("ni,tik->tnk",x,(exact[:,0]-exact[:,1])/2)
            errors["exact_mean_field"] = errors_by_document(exact_delta, true)
            comparisons = method_comparison(errors)
            predicted_nll = np.stack([ensemble_contrast(x,y,[w+d,w-d],h) for d in model])
            actual_nll = np.asarray([[ensemble_contrast(x,y,pair,h) for pair in seed] for seed in trajectories])
            nll_doc_error = (actual_nll-predicted_nll[None]).reshape(len(sm.SEEDS),len(sm.TIMES),48,4).mean(axis=-1)
            primary = all(comparisons[m]["relative_improvement"]>.20 and comparisons[m]["crossed95"][0]>0
                          for m in ("factorized","best_common"))
            summary["cells"][f"{source}/h{h}"] = {
                "methods":comparisons, "primary_pass":primary,
                "true_pulse_rms_by_time":np.sqrt((true**2).mean((0,2,3))).tolist(),
                "best_temperatures_by_seed_time":np.array(sm.TEMPERATURES)[ti].tolist(),
                "best_independent_rates_by_seed_time":np.array(sm.RATES)[ri].tolist(),
                "predicted_label_contrast_by_time":predicted_nll.mean(1).tolist(),
                "actual_label_contrast_by_time":actual_nll.mean((0,2)).tolist(),
                "label_doc_mae_by_time":np.abs(nll_doc_error).mean((0,2)).tolist(),
            }
            print(source,h,"RMSE", {k:round(r["rmse"],6) for k,r in comparisons.items()},flush=True)
    summary["all_primary_pass"] = all(v["primary_pass"] for v in summary["cells"].values())
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=RESULTS/"scores.json")
    score(parser.parse_args().out)
