"""Open a family after its prediction digest has been committed and score its forecasts."""
import argparse
import csv
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np

import predict as p
from market_score import certificate_packet, opened_bounds


def dense_rows(capture, meta, names, packets, arrays):
    path=capture/"teacher.npy"
    zt=np.load(path,mmap_mode="r",allow_pickle=False)
    if zt.shape!=(len(packets),int(meta["valid"])) or zt.dtype.str!="<f4":
        raise ValueError("Wrong full-record dimensions or dtype")
    n,m=len(packets),len(names)
    dense=np.empty((n,m))
    bounds=np.empty((n,m,m),dtype=np.int64)
    for i, teacher in enumerate(zt):
        z=np.stack([a[i].astype(float) for a in arrays])
        ts=p.certified_softmax(teacher)
        if certificate_packet(teacher,512,ts).tobytes()!=packets[i].tobytes():
            raise ValueError(f"Reopened record {i} does not reproduce its committed packet")
        lt,lq=p.normalized(teacher),p.normalized(z)
        probs=np.exp(lt)
        dense[i]=np.einsum("j,ij->i",probs,lt-lq)
        partitions=[p.certified_softmax(a)[2] for a in z]
        h=np.zeros((m,m),dtype=np.int64)
        for a,b in combinations(range(m),2):
            lo,hi=opened_bounds(ts,z[a],z[b],partitions[a],partitions[b])
            h[a,b]=p.ticks(hi,True)
            h[b,a]=-p.ticks(lo,False)
        bounds[i]=h
    return dense,bounds,p.digest(path)


def stats(gaps, truth, dense_mean, scores, names):
    a,b=np.triu_indices(len(names),1)
    d=truth[a,b]
    g=gaps[a,b]
    material=np.abs(d)>p.GAMMA
    reversed_=(d*g<0)&material
    choice=int(np.argmin(scores))
    regret=float(dense_mean[choice]-dense_mean.min())
    return {"winner":names[choice],"regret":regret,"material_winner_error":bool(regret>p.GAMMA),
            "mae":float(np.mean(np.abs(g-d))),"pairs":len(d),"material_pairs":int(material.sum()),
            "material_reversals":int(reversed_.sum()),"reversal_fraction_all":float(reversed_.mean()),
            "reversal_fraction_material":float(reversed_.sum()/material.sum()) if material.any() else None,
            "material_predicted_ties":int(((g==0)&material).sum())}


def quant(vals):
    return [float(x) for x in np.quantile(vals,[.025,.975])]


def score_cell(names,c,doc_dense,doc_bounds):
    n=len(c["doc_ids"])
    a=names.index(c["initial"])
    order=[c["doc_ids"].index(doc) for doc in c["order"]]
    h=np.array(c["upper_ticks"],dtype=np.int64)
    opened=np.minimum(h,doc_bounds)
    # Check that both independent enclosures intersect for every document pair.
    low=np.maximum(-h.transpose(0,2,1),-doc_bounds.transpose(0,2,1))
    if np.any(low>opened):
        raise ArithmeticError("An opened contrast contradicts the sealed interval")
    tau=c["threshold_ticks"]
    traj=p.trajectory(h,opened,order)
    truth=p.first(traj,tau,a)
    other=p.first(traj,tau,None)
    dense=doc_dense.mean(0)
    dense_gap=dense[:,None]-dense[None,:]
    methods={}
    for method,values in c["per_doc_gaps"].items():
        methods[method]=stats(np.array(values).mean(axis=0),dense_gap,dense,
                              np.array(c["per_doc_scores"][method]).mean(0),names)
    maes={m:v["mae"] for m,v in methods.items()}
    strongest=min(("uniform","grouped"),key=lambda m:(maes[m],m))
    baseline=maes[strongest]
    py_rng=np.random.Generator(np.random.PCG64(2026120711))
    random=[]
    for _ in range(1000):
        random.append(p.first(p.trajectory(h,opened,py_rng.permutation(n)),tau,a))
    predictions={}
    for m,count in c["predicted_crossings"].items():
        ct=count["fixed"]
        predictions[m]={"predicted":ct,"absolute_error":abs(ct-truth),
                        "predicts_noncertification":ct==n+1,
                        "predicts_correct_success_status":(ct==n+1)==(truth==n+1)}
    return {"N":n,"actual_fixed":truth,"actual_any":other,"certified":truth<=n,
            "paid_full_record_count":min(truth,n),"initial":c["initial"],"order":c["order"],
            "winner":names[int(np.argmin(dense))],"true_mean_dense_kl":dict(zip(names,map(float,dense))),
            "point":methods,"predictions":predictions,"better_uniform_or_grouped":strongest,
            "raw_improvement_over_better":baseline-maes["geometric"],
            "relative_improvement_over_better":1-maes["geometric"]/baseline if baseline else None,
            "midpoint_accepted":predictions["midpoint"]["absolute_error"]<=max(2,math.ceil(n/10)),
            "random_025_50_975":[int(v) for v in np.quantile(random,[.025,.5,.975],method="inverted_cdf")],
            "random_first_fixed":random,"upper_regret_ticks_by_rival":traj[:,a,:].tolist(),
            "upper_regret_ticks_all_candidates":traj.max(axis=2).tolist(),
            "doc_ids":c["doc_ids"],"per_doc_dense_kl":doc_dense.tolist(),"opened_upper_ticks":opened.tolist()}


def bootstraps(names,cells,score):
    """Paired article resampling independently by corpus, preserving all model pairs."""
    rng=np.random.Generator(np.random.PCG64(2026120713))
    a,b=np.triu_indices(len(names),1)
    methods=list(next(iter(cells.values()))["per_doc_gaps"])
    per={}
    original={}
    action_uncertainty={}
    for src in sorted(cells):
        c=cells[src]
        dense=np.array(score[src]["per_doc_dense_kl"])
        gold=dense[:,a]-dense[:,b]
        err={m:np.asarray(c["per_doc_gaps"][m])[:,a,b]-gold for m in methods}
        sample_indices=rng.integers(0,len(dense),size=(10000,len(dense)))
        weights=np.zeros((10000,len(dense)),dtype=float)
        np.add.at(weights,(np.arange(10000)[:,None],sample_indices),1./len(dense))
        boot={m:np.abs(weights@err[m]).mean(axis=1) for m in methods}
        dense_draw=weights@dense
        true_gap=dense_draw[:,a]-dense_draw[:,b]
        action_uncertainty[src]={}
        for m in methods:
            proxy_gap=weights@np.asarray(c["per_doc_gaps"][m])[:,a,b]
            observed_choice=names.index(c["predicted_winner"][m])
            draw_choice=np.argmin(weights@np.asarray(c["per_doc_scores"][m]),axis=1)
            material_reversals=((true_gap*proxy_gap<0)&(np.abs(true_gap)>p.GAMMA)).mean(axis=1)
            action_uncertainty[src][m]={"fixed_selected_file_regret_95":quant(dense_draw[:,observed_choice]-dense_draw.min(axis=1)),
                    "reselect_in_resample_regret_95":quant(dense_draw[np.arange(len(weights)),draw_choice]-dense_draw.min(axis=1)),
                    "material_reversal_fraction_all_95":quant(material_reversals)}
        observed={m:float(np.abs(err[m].mean(axis=0)).mean()) for m in methods}
        per[src]=boot
        original[src]=observed

    def paired(boot,point):
        output={m:{"mae":point[m],"mae_95":quant(boot[m])} for m in methods}
        for m in ("uniform","grouped","midpoint","arithmetic","single_by_id"):
            output[m]["minus_geometric_95"]=quant(boot[m]-boot["geometric"])
        ref=min(point["uniform"],point["grouped"])
        out=np.minimum(boot["uniform"],boot["grouped"])-boot["geometric"]
        output["better_simple_minus_geometric"]={"estimate":ref-point["geometric"],"ci_95":quant(out),
                    "relative_improvement":1.-point["geometric"]/ref if ref else None}
        return output

    # Arithmetic mean of the two cell MAEs for each fixed reader. The better
    # family baseline is whichever fixed simple reader has lower family MAE.
    by_family={m:np.mean([d[m] for d in per.values()],axis=0) for m in methods}
    family_observed={m:float(np.mean([d[m] for d in original.values()])) for m in methods}
    family=paired(by_family,family_observed)
    # Also report the tougher corpus-specific oracle, which may switch readers.
    oracle_draws=np.mean([np.minimum(d["uniform"],d["grouped"])-d["geometric"] for d in per.values()],axis=0)
    oracle_ref=float(np.mean([min(d["uniform"],d["grouped"]) for d in original.values()]))
    family["per_corpus_best_minus_geometric"]={"estimate":oracle_ref-family_observed["geometric"],
              "ci_95":quant(oracle_draws),"relative_improvement":1.-family_observed["geometric"]/oracle_ref if oracle_ref else None}
    return {"draws":10000,"seed":2026120713,"within_corpus_resamples":"paired uniform article index draws with replacement; independent draws for the two sorted corpus IDs",
            "cells":{src:paired(per[src],original[src]) for src in sorted(cells)},
            "cell_recommendations_and_reversals":action_uncertainty,"family":family}


def run(capture,prediction_path,sha,out):
    if len(sha)!=64 or p.digest(prediction_path)!=sha.lower():
        raise ValueError("Prediction SHA-256 mismatch; dense records remain unopened")
    pred=json.loads(prediction_path.read_bytes())
    meta,names,packets,arrays,inputs=p.public_inputs(capture)
    if (pred["input_sha256"]!=inputs or pred["names"]!=names or pred["family"]!=meta["family"]
            or pred["prediction_source_sha256"]!=p.digest(Path(p.__file__))):
        raise ValueError("The public capture or prediction code differs from the sealed inputs")
    dense,opened,teacher_sha=dense_rows(capture,meta,names,packets,arrays)
    cells={}
    for src,c in pred["cells"].items():
        idx=[[i for i,r in enumerate(meta["rows"]) if r["corpus"]==src and r["id"]==doc] for doc in c["doc_ids"]]
        if any(len(i)!=4 for i in idx):
            raise ValueError("Wrong paired document blocks")
        cells[src]=score_cell(names,c,dense[idx].mean(axis=1),opened[idx].sum(axis=1))
    boot=bootstraps(names,pred["cells"],cells)
    condition=boot["family"]["better_simple_minus_geometric"]
    meets=(condition["relative_improvement"] is not None and condition["relative_improvement"]>=.20
           and condition["ci_95"][0]>0)
    result={"family":pred["family"],"names":names,"gamma":p.GAMMA,"predictions_sha256":sha,"teacher_npy_sha256":teacher_sha,
            "bytes_per_doc":pred["bytes_per_doc"],"dense_npy_payload_bytes":len(meta["rows"])*meta["valid"]*4,
            "dense_npy_container_bytes":(capture/"teacher.npy").stat().st_size,
            "rows":len(packets),"candidate_row_evaluations":len(packets)*len(names),
            "cells":cells,"bootstrap":boot,"family_geometric_accuracy_gate":bool(meets)}
    for c in cells.values():
        c["paid_full_payload_bytes"]=c["paid_full_record_count"]*pred["bytes_per_doc"]["full"]
        for item in c["predictions"].values():
            item["encoded_error_in_read_byte_units"]=item["absolute_error"]*pred["bytes_per_doc"]["full"]
    out.mkdir(parents=True,exist_ok=True)
    p.dump(out/"report.json",result)
    with (out/"results.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["family","corpus","N","dense_winner","actual_fixed","actual_any","method","forecast","absolute_error","winner","regret","pair_mae","material_reversals","material_pairs"])
        for src,c in cells.items():
            for m,r in c["predictions"].items():
                s=c["point"].get(m,{})
                w.writerow([pred["family"],src,c["N"],c["winner"],c["actual_fixed"],c["actual_any"],m,r["predicted"],r["absolute_error"],
                            s.get("winner",""),s.get("regret",""),s.get("mae",""),s.get("material_reversals",""),s.get("material_pairs","")])
    print(json.dumps({"family":pred["family"],"report_sha256":p.digest(out/"report.json")},ensure_ascii=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture",type=Path,required=True)
    ap.add_argument("--predictions",type=Path,required=True)
    ap.add_argument("--prediction-sha256",required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    run(args.capture,args.predictions,args.prediction_sha256,args.output)
