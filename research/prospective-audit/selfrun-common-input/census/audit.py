"""Audit every legal deployment menu against dense teacher KL, after both forecast locks."""
import argparse
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import dense_audit as first
from market_score import certified_softmax, opened_bounds

GAMMA=first.GAMMA
STRATA=("early","middle","late")


def candidate_losses(work, family, forecast, packet_lock):
    folder=work/"census"/family
    teacher_path=work/family/"teacher.npy"
    if first.sha(teacher_path)!=packet_lock["families"][family]["teacher_sha256"]:
        raise ValueError("Unexpected teacher")
    teacher=np.load(teacher_path,mmap_mode="r",allow_pickle=False)
    manifest_path=folder/"manifest.json"
    if first.sha(manifest_path)!=forecast["capture_manifest_sha256"]:
        raise ValueError("Capture manifest does not match prediction")
    manifest=first.read(manifest_path)
    if first.sha(folder/"rows.json")!=forecast["rows_sha256"] or manifest["array_sha256"]!=forecast["candidate_sha256"]:
        raise ValueError("Wrong positions or candidates")
    rows=first.read(folder/"rows.json")["rows"]
    # Precompute this fixed teacher once per position, not once per candidate.
    reference=[]
    for z in teacher:
        lp=first.normal(z)
        reference.append((lp,np.exp(lp),certified_softmax(z)))
    result={}
    for name, expected in sorted(forecast["candidate_sha256"].items()):
        path=folder/(name+".npy")
        if first.sha(path)!=expected:
            raise ValueError("Wrong array "+name)
        matrix=np.load(path,mmap_mode="r",allow_pickle=False)
        if matrix.shape!=teacher.shape or matrix.dtype.str!="<f4":
            raise ValueError("Wrong captured logits shape/type")
        metrics=[]
        for j,z in enumerate(matrix):
            lp,p,t=reference[j]
            lq=first.normal(z)
            zpart=certified_softmax(z)[2]
            # Comparing candidate KL to the KL of the teacher itself gives an independent interval.
            limits=opened_bounds(t,z.astype(float),teacher[j].astype(float),zpart,t[2])
            value=float(np.dot(p,lp-lq))
            if not limits[0]<=value<=limits[1]:
                raise ValueError(f"KL point outside outward interval at {family}:{name}/{j}")
            metrics.append({"kl":value,"bounds":list(limits),"nll":float(-lq[rows[j]["target_id"]]),
                            "hit":int(np.argmax(z)==rows[j]["target_id"])})
        result[name]={"mean":math.fsum(x["kl"] for x in metrics)/len(metrics),
                      "bounds":first.mean_interval([x["bounds"] for x in metrics]),
                      "nll":math.fsum(x["nll"] for x in metrics)/len(metrics),"rows":metrics}
    return result


def census(family,forecast,losses):
    length={"smol135":30,"qwen05":24}[family]
    size=length//3
    groups=[[f"block-{j:02d}" for j in range(start,start+size-3)] for start in (0,size,2*size)]
    expected={"/".join(t) for t in product(*groups)}
    if expected!=set(forecast["menus"]):
        raise ValueError("Population differs from the registered Cartesian product")
    policies=(*STRATA,"midpoint","matched_qeval","paired","separate","anchored_midpoint")
    fixed={method:Counter() for method in policies}
    regret={method:[] for method in policies}
    widths={name:Counter() for name in first.GUARANTEES}
    stops={name:0 for name in first.GUARANTEES}
    corrections=0
    errors=[]
    lottery_regret=[]
    lottery_fails=0
    costs=forecast["tiers"]
    exact_wins=Counter()
    for key, menu in forecast["menus"].items():
        if menu["status"]!="ok":
            for method in policies:fixed[method]["failed"]+=1
            for method in widths:widths[method]["failed"]+=1
            continue
        names=key.split("/")
        kls={n:losses[n]["mean"] for n in names}
        true_best=min(names,key=lambda n:(kls[n],n))
        exact_wins[STRATA[names.index(true_best)]]+=1
        delta={n:kls[n]-kls[true_best] for n in names}
        for n,gap in delta.items():
            bounds=[losses[n]["bounds"][0]-min(losses[v]["bounds"][1] for v in names),
                    losses[n]["bounds"][1]-min(losses[v]["bounds"][0] for v in names)]
            if abs(gap-GAMMA)<=1.e-8 or bounds[0]<=GAMMA<bounds[1]:
                errors.append([key,n,"threshold numerically unresolved"])
        lottery_regret.extend(delta.values())
        lottery_fails+=sum(x>GAMMA for x in delta.values())
        for bits in ("4","8"):
            picks=menu["picks"][bits]
            for method in first.GUARANTEES:
                selected=picks[method]
                if selected is not None and delta[selected]>GAMMA:
                    errors.append([key,bits,method,delta[selected]])
        for method in first.GUARANTEES:
            stopped=menu["first_bits"][method]
            widths[method][str(stopped) if stopped is not None else "abstained"]+=1
            stops[method]+=costs[str(stopped or 8)]["native_bytes"]
        selected=dict(zip(STRATA,names))
        selected.update(menu["picks"]["8"])
        for method in policies:
            pick=selected[method]
            if pick is None:
                fixed[method]["abstained"]+=1
            else:
                gap=delta[pick]
                fixed[method]["adeq" if gap<=GAMMA else "error"]+=1
                regret[method].append(gap)
        both=all(delta[selected[m]]>GAMMA for m in ("midpoint","matched_qeval"))
        c=selected["paired"]
        corrections+=int(c is not None and delta[c]<=GAMMA and both)
    n=len(expected)
    # An independent sum/product count conditions on the selected candidate. It never enumerates complete menus.
    factor={}
    if len(losses)==sum(map(len,groups)):
        points=costs["8"]["points"]
        # Tie priorities follow original policy early, late, middle.
        tie={a:i for i,group in enumerate([groups[0],groups[2],groups[1]]) for a in group}
        for method in ("early","middle","late","midpoint","matched_qeval"):
            count=0
            for g,group in enumerate(groups):
                if method in STRATA and method!=STRATA[g]:
                    continue
                for x in group:
                    other_groups=[h for h in groups if h is not group]
                    def ok(y):
                        wins=(method in STRATA or (points[method][x],tie[x])<(points[method][y],tie[y]))
                        return wins and losses[x]["mean"]-losses[y]["mean"]<=GAMMA
                    count+=math.prod(sum(ok(y) for y in h) for h in other_groups)
            if count!=fixed[method]["adeq"]:raise ValueError(f"Independent count mismatch: {method} {count}")
            factor[method]=count
    return dict(denominator=n, fixed_8bit={m:dict(v) for m,v in fixed.items()},
                mean_regret_issued={m:(math.fsum(v)/len(v) if v else None) for m,v in regret.items()},
                corrected_both=corrections,numerical_flags=errors,first_width={m:dict(v) for m,v in widths.items()},
                total_bytes_if_each_menu_separately_bought=stops,uniform_lottery_mean_regret=math.fsum(lottery_regret)/len(lottery_regret) if lottery_regret else None,
                uniform_lottery_bad_actions=lottery_fails,uniform_lottery_total_actions=len(lottery_regret),
                best_zero_byte_success=max(fixed[s]["adeq"] for s in STRATA),strict_wins_by_stratum=exact_wins,
                factorized_adequate_counts=factor)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work",type=Path,required=True)
    ap.add_argument("--prediction-commit",required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    forecasts={f:first.committed(args.prediction_commit,HERE/"records"/(f+"-forecast.json")) for f in first.FAMILIES}
    locked=first.committed(args.prediction_commit,HERE.parent/"records"/"packet-lock.json")
    initial=first.committed(args.prediction_commit,HERE.parent/"records"/"menus.json")
    results={}
    for f,p in forecasts.items():
        if p["packets_sha256"]!=locked["families"][f]["packet_manifest_sha256"]:
            raise ValueError("Different packet archive")
        losses=candidate_losses(args.work,f,p,locked)
        overlaps={alias:values["promoted_blocks"][0] for alias,values in initial["families"][f]["files"].items()}
        first_result=first.read(args.work/"dense.json")["families"][f]["scopes"]["all"]["kl"]
        if any(abs(first_result[k]-losses[f"block-{j:02d}"]["mean"])>1e-12 for k,j in overlaps.items()):
            raise ValueError("Dense overlap disagrees with earlier experiment")
        results[f]={"summary":census(f,p,losses),"candidates":losses}
    with args.out.open("x",encoding="utf8",newline="\n") as dest:
        json.dump({"prediction_commit":args.prediction_commit,"families":results},dest,indent=2,allow_nan=False)
        dest.write("\n")
    print(json.dumps({f:r["summary"] for f,r in results.items()}))


if __name__=="__main__":
    main()
