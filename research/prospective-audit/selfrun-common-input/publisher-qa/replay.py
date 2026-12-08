"""Portable independent replay of all task scorings, averages and publisher-pair intervals."""
from collections import Counter
from itertools import combinations
import re
import string

import numpy as np

from inputs import HERE, PUBS, FAMILIES, read, sha


def normalize(t):
    t = t.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", t).split()


def score(pred, gold):
    a,b=normalize(pred),normalize(gold)
    hits=sum((Counter(a)&Counter(b)).values())
    return int(a==b), 2.0*hits/(len(a)+len(b)) if hits else 0.0


def main():
    results=read(HERE/"results.json")
    assert results["rows_results_sha256"]==sha(HERE/"rows-results.json") and results["forecast_sha256"]==sha(HERE/"forecasts.json")
    base=read(HERE/"inputs.json")["rows"]
    src=read(HERE/"rows-results.json")
    assert len(src)==384
    ix=np.random.default_rng(20261208).integers(0,48,(10000,48))
    def check(x, ref):
        assert np.isclose(np.mean(x),ref["mean"],atol=1e-13,rtol=1e-13)
        assert np.allclose(np.quantile(x[ix].mean(axis=1),[.025,.975]),ref["percentile95"],atol=1e-13,rtol=1e-13)
    for f in FAMILIES:
        family=results["families"][f]
        all_vec={}
        for n in ("teacher",*PUBS):
            rows=[r for r in src if r["family"]==f and r["model"]==n]
            assert [r["id"] for r in rows]==[r["id"] for r in base]
            for d,r in zip(base,rows):
                ans=bytes.fromhex(r["greedy"]["raw_hex"]).split(b"\n",1)[0].decode("utf-8",errors="replace")
                assert ans==r["greedy"]["answer"] and 1<=len(r["greedy"]["ids"])<=16
                pairs=[score(ans,a["text"]) for a in d["answers"]]
                assert r["em"]==max(x for x,_ in pairs) and abs(r["f1"]-max(y for _,y in pairs))<1e-14
                assert r["first_nll"]==r["first_gold_token_nll"][0]
                assert abs(sum(r["first_gold_token_nll"])-r["sequence_nll"])<1e-11
            metrics=family["model_metrics"][n]
            vec={m:np.array([r[m] for r in rows]) for m in metrics if m!="token_nll"}
            all_vec[n]=vec
            for m,x in vec.items():
                check(x,metrics[m])
            counts=np.array([r["gold_tokens"] for r in rows])
            x=vec["sequence_nll"]
            assert np.isclose(x.sum()/counts.sum(),metrics["token_nll"]["mean"])
            assert np.allclose(np.quantile(x[ix].sum(axis=1)/counts[ix].sum(axis=1),[.025,.975]),metrics["token_nll"]["percentile95"])
        for a,b in combinations(PUBS,2):
            for m,ref in family["contrasts"][a+"/"+b].items():
                check(all_vec[a][m]-all_vec[b][m],ref)
    controls=read(HERE/"within-title.json")
    forecasts=read(HERE/"forecasts.json")["families"]
    for f in FAMILIES:
        panel=results["families"][f]
        risks={n:panel["model_metrics"][n]["kl"]["mean"] for n in PUBS}
        for b,tier in forecasts[f]["tiers"].items():
            choices={**tier["menu"]["picks"],**{"sparse_"+k:v.get("pick") for k,v in tier["sparse"].items()}}
            for m,n in choices.items():
                observed=panel["outcomes"][b][m]
                assert observed["pick"]==n
                if n is not None:
                    assert abs(observed["regret"]-(risks[n]-min(risks.values())))<1e-13
                    assert observed["qualifies"]==(observed["regret"]<=1e-4)
        title=controls[f]
        observed_counts={k:0 for k in title["conditional_eligible_actions"]}
        for id_,sets in title["per_title"].items():
            risk={r["model"]:r["kl"] for r in src if r["family"]==f and r["id"]==id_ and r["model"] in PUBS}
            assert set(sets["extra"])==set(sets["mixed"])-(set(sets["sparse"])|set(sets["native"]))
            for k,names in sets.items():
                observed_counts[k]+=len(names)
                assert all(risk[n]-min(risk.values())<=1e-4 for n in names)
        assert observed_counts==title["conditional_eligible_actions"]
    print("384 QA rows, all EM/F1 and token NLL reductions, paired bootstrap intervals, four primary budget decisions and 96 title comparisons reproduced.")


if __name__=="__main__":
    main()
