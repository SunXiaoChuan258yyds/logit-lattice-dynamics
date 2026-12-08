"""Rebuild the dense market and official task outcomes from recorded binary32 arrays."""
import argparse
from itertools import combinations
import platform
import runpy

import numpy as np

from capture_qa import git_binding
from inputs import FAMILIES, HERE, PUBS, WORK, read, save, sha

EVAL_URL="https://worksheets.codalab.org/rest/bundles/0xbcd57bee090b421c982906709c8c27e1/contents/blob/"
EVAL_SHA="f5a673dbbd173e29e9ea38f1b2091d883583b77b3a4c17144b223fb0f2f9bd09"
NAMES=("teacher",*PUBS)
METRICS=("kl","first_nll","sequence_nll","f1","em")


def logp(z):
    x=z.astype(np.float64)
    x-=np.max(x,axis=-1,keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1,keepdims=True))


def interval(arr, samples):
    x = np.asarray(arr,np.float64)
    values=x[samples].mean(axis=1)
    return dict(mean=float(x.mean()),percentile95=np.quantile(values,[.025,.975]).tolist())


def checked(fam, data, forecast, samples, official):
    folder=WORK/fam
    docs=data["rows"]
    ref=read(folder/"rows.json")
    assert [x["id"] for x in docs]==[x["id"] for x in ref["documents"]]
    assert sha(folder/"packets/packets.json")==forecast["packets_sha256"]
    assert sha(folder/"row-forecasts.json")==forecast["row_forecasts_sha256"]
    row_bounds=read(folder/"row-forecasts.json")
    receipts={}
    vectors={}
    raw=[]
    teacher=np.load(folder/"teacher.npy",mmap_mode="r",allow_pickle=False)
    assert sha(folder/"teacher.npy")==read(folder/"packets/packets.json")["teacher_sha256"]
    independent=read(WORK/"independent-first.json")["risks"][fam]
    check_errors={}
    teacher_lp=logp(teacher)
    prob=np.exp(teacher_lp)
    grid=[dict(paragraphs=[dict(qas=[dict(id=x["id"],answers=x["answers"])])]) for x in docs]
    for name in NAMES:
        first=read(folder/(name+"-first.json"))
        task=read(folder/(name+"-task.json"))
        assert first["first_logits_sha256"]==sha(folder/(name+".npy"))
        assert task["gold_logits_sha256"]==sha(folder/(name+"-gold.npy"))
        assert task["raw_task_sha256"]==sha(folder/(name+"-raw.json"))
        assert task["rows_sha256"]==first["rows_sha256"]==forecast["rows_sha256"]==sha(folder/"rows.json")
        assert first["weight_sha256"]==task["weight_sha256"]==data["weights"][fam+"-"+name]["sha256"]
        if name!="teacher":
            assert forecast["candidate_sha256"][name]==first["first_logits_sha256"]
        z = np.load(folder/(name+".npy"),mmap_mode="r",allow_pickle=False)
        gold = np.load(folder/(name+"-gold.npy"),mmap_mode="r",allow_pickle=False)
        tasks=read(folder/(name+"-raw.json"))
        assert z.shape==(48,ref["width"]) and len(tasks)==48 and gold.shape[1]==ref["width"]
        lp=logp(z)
        kl=np.einsum("ij,ij->i",prob,teacher_lp-lp)
        if name!="teacher":
            error=float(np.max(np.abs(kl-np.asarray(independent[name]["rows"]))))
            assert error<1e-10
            check_errors[name]=error
        vec={m:[] for m in (*METRICS,"gold_tokens")}
        offset=0
        predictions={}
        for i,(obs,d) in enumerate(zip(tasks,docs)):
            targets=obs["target_ids"]
            assert d["id"]==obs["id"] and targets==ref["documents"][i]["target_ids"]
            n=len(targets)-1
            first_nll=-lp[i,targets[0]]
            other=-logp(gold[offset:offset+n])[np.arange(n),targets[1:]] if n else np.array([],dtype=float)
            offset+=n
            gens=obs["greedy"]
            assert len(gens["ids"])<=16 and bytes.fromhex(gens["raw_hex"]).split(b"\n",1)[0].decode("utf-8",errors="replace")==gens["answer"]
            predictions[d["id"]]=gens["answer"]
            refs=[a["text"] for a in d["answers"]]
            vals=dict(kl=float(kl[i]),first_nll=float(first_nll),sequence_nll=float(first_nll+other.sum()),
                      gold_tokens=len(targets),f1=float(official["metric_max_over_ground_truths"](official["f1_score"],gens["answer"],refs)),
                      em=float(official["metric_max_over_ground_truths"](official["exact_match_score"],gens["answer"],refs)))
            for k,v in vals.items():
                vec[k].append(v)
            raw.append(dict(family=fam,model=name,id=d["id"],title=d["title"],first_gold_ids=targets,
                       greedy=gens,first_gold_token_nll=[float(first_nll),*other.tolist()],**vals))
        assert offset==len(gold)
        scores=official["evaluate"](grid,predictions)
        assert np.isclose(scores["f1"]/100,np.mean(vec["f1"])) and np.isclose(scores["exact_match"]/100,np.mean(vec["em"]))
        vectors[name]={k:np.array(values) for k,values in vec.items()}
        stop_counts={s:sum(row["greedy"]["stop"]==s for row in tasks) for s in ("cap","eog","newline")}
        receipts[name]=dict(first=first,task=task,official_scores_percent=scores,stop_counts=stop_counts,
                            blank_answers=sum(not text.strip() for text in predictions.values()))
    model_metrics={}
    for name,vec in vectors.items():
        model_metrics[name]={m:interval(vec[m],samples) for m in METRICS}
        token_ratio=vec["sequence_nll"][samples].sum(axis=1)/vec["gold_tokens"][samples].sum(axis=1)
        model_metrics[name]["token_nll"]=dict(mean=float(vec["sequence_nll"].sum()/vec["gold_tokens"].sum()),
                percentile95=np.quantile(token_ratio,[.025,.975]).tolist(),tokens=int(vec["gold_tokens"].sum()))
    contrasts={}
    for a,b in combinations(PUBS,2):
        key=a+"/"+b
        contrasts[key]={m:interval(vectors[a][m]-vectors[b][m],samples) for m in METRICS}
        dense=vectors[a]["kl"]-vectors[b]["kl"]
        for width,tier in forecast["tiers"].items():
            for method in ("paired","separate"):
                low,high=tier[method][key]
                assert low<=dense.mean()<=high
            for mode,item in tier["sparse"].items():
                if item["status"]!="unavailable":
                    low,high=item["bounds"][key]
                    assert low<=dense.mean()<=high
            for i,row in enumerate(row_bounds[width]):
                assert row["id"]==docs[i]["id"]
                for bypair in (row["native"],*row["sparse"].values()):
                    low,high=bypair[key]
                    assert low<=dense[i]<=high
    mean_risk={n:model_metrics[n]["kl"]["mean"] for n in PUBS}
    mean_f1={n:model_metrics[n]["f1"]["mean"] for n in PUBS}
    regret={n:v-min(mean_risk.values()) for n,v in mean_risk.items()}
    outcomes={}
    for b,tier in forecast["tiers"].items():
        choices=dict(tier["menu"]["picks"])
        choices.update({"sparse_"+k:v.get("pick") for k,v in tier["sparse"].items()})
        outcomes[b]={m:dict(pick=n,regret=regret[n] if n else None,qualifies=regret[n]<=1e-4 if n else None) for m,n in choices.items()}
        for m in ("paired","separate","anchored_midpoint","sparse_avx2","sparse_offset"):
            assert outcomes[b][m]["qualifies"] is not False
    winners=[n for n in PUBS if regret[n]==0]
    bestf1=[n for n,v in mean_f1.items() if v==max(mean_f1.values())]
    return dict(receipts=receipts,model_metrics=model_metrics,contrasts=contrasts,regret=regret,outcomes=outcomes,
                maximum_row_kl_recomputation_errors=check_errors,
                kl_winners=winners,f1_winners=bestf1, kl_winner_f1_shortfall={n:max(mean_f1.values())-mean_f1[n] for n in winners},
                identical_first_logits=[[a,b] for a,b in combinations(PUBS,2) if forecast["candidate_sha256"][a]==forecast["candidate_sha256"][b]]),raw


def main(lock,out):
    git_binding(lock,"forecasts.json")
    forecasts=read(HERE/"forecasts.json")
    data=read(HERE/"inputs.json")
    assert forecasts["inputs_sha256"]==sha(HERE/"inputs.json")
    code=WORK/"evaluate-v1.1.py"
    assert sha(code)==EVAL_SHA
    off=runpy.run_path(str(code))
    samples=np.random.default_rng(20261208).integers(0,48,size=(10000,48))
    summary={}
    all_raw=[]
    for f in FAMILIES:
        summary[f],raw=checked(f,data,forecasts["families"][f],samples,off)
        all_raw.extend(raw)
    import hashlib
    boot=dict(seed=20261208,draws=10000,titles=48,index_sha256=hashlib.sha256(samples.astype("<i8").tobytes()).hexdigest(),
              numpy=np.__version__,python=platform.python_version())
    save(out/"rows-results.json",all_raw)
    save(out/"results.json",dict(forecast_lock=lock,forecast_sha256=sha(HERE/"forecasts.json"),
        inputs_sha256=sha(HERE/"inputs.json"),rows_results_sha256=sha(out/"rows-results.json"),bootstrap=boot,
        scoring_source=EVAL_URL,scoring_sha256=EVAL_SHA,families=summary))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--lock",required=True)
    from pathlib import Path
    p.add_argument("--output",type=Path,default=HERE)
    a=p.parse_args()
    main(a.lock,a.output)
