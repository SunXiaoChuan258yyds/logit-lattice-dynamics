"""Descriptive post-reveal document resampling of frozen actions. Run --raw PATH --write to regenerate."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPORT = HERE / "sensitivity-after-reveal.json"
SEED = 20261207
REPLICATES = 100000
CORPORA = ("lambada","wiki")
POLICIES = ("native","qeval","fixed_B")
PAIRS = ((0,1),(0,2),(1,2))
METRICS = ("mean_word_nll_nat","whole_word_accuracy_percentage_points")
SOURCE_SHA = {
    "inputs.json":"fc3d92e1986857b044bfc48a48ac5b5a546e87050bf2a249d6b8ecf323709e36",
    "predictions.json":"44354eb7999e3e03f5aefb33e568c20f6ea0d1d8393ad8d7d2eded194b370e68",
    "results.json":"3ec912d412efe24e8d0faf9f1353db6b8f9022488621b97437acdc8b1fca8160",
    "raw-index.json":"083f1166e1f0b44f03526b9a7f983d8d25ac0625763ec63fb7c5442da01f927a",
    "preflight.json":"224417f1aa172bbabe9ff9b334405116545f4de31fb1804a87c3d85c4caaed8f",
}


def digest(b):return hashlib.sha256(b).hexdigest()


def sources():
    out={}
    for name,expected in SOURCE_SHA.items():
        raw=(HERE/name).read_bytes()
        if digest(raw)!=expected:raise ValueError("Changed registered source "+name)
        out[name]=json.loads(raw)
    return out


def frozen_actions(sources,fam,corpus):
    forecast=sources["predictions.json"]["tasks"][f"{fam}/{corpus}/all"]
    return dict(native=forecast["progressive"]["pick"],qeval=forecast["qeval"]["pick"],fixed_B=fam+"-bartowski")


def extract(work,src):
    inv=src["inputs.json"];raw_index=src["raw-index.json"]["files"];cases={}
    ids={c:[d["index"] for d in inv["dataset"]["documents"] if d["corpus"]==c] for c in CORPORA}
    for fam in inv["base_models"]:
        tokens=json.loads((work/fam/"tokens.json").read_bytes())
        canonical=json.dumps(tokens,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode("utf-8")
        expected=src["preflight.json"]["files"][fam+"-teacher"]["observed_ids_sha256"]
        assert digest(canonical)==expected
        token_map={r["index"]:r for r in tokens}
        for corpus in CORPORA:
            actions=frozen_actions(src,fam,corpus)
            values={}
            for name in sorted(set(actions.values())):
                scores=[]
                for idx in ids[corpus]:
                    r=token_map[idx];assert r["aligned"]
                    target=r["full"][len(r["context"]):]
                    relative=f"{fam}/capture/{name}/{idx}.npy"
                    blob=(work/relative).read_bytes()
                    assert digest(blob)==raw_index[relative]["sha256"]
                    z=np.load(io.BytesIO(blob),allow_pickle=False).astype(np.float64)
                    assert len(z)==len(target)>0
                    z-=z.max(axis=1,keepdims=True)
                    nll=np.log(np.exp(z).sum(axis=1))-z[np.arange(len(target)),target]
                    scores.append([math.fsum(nll),int(np.array_equal(z.argmax(axis=1),target))])
                values[name]=scores
            cases[fam+"/"+corpus]=dict(actions=actions,models=values)
    source_rows={c:[d["source_row"] for d in inv["dataset"]["documents"] if d["corpus"]==c] for c in CORPORA}
    return dict(registered_document_ids=ids,source_parquet_rows=source_rows,
                columns=["target_sequence_nll_nat","exact_word_hit"],cases=cases)


def percentiles(x):
    return np.quantile(x,[.025,.975],method="linear").tolist()


def analyze(data,src):
    old=src["results.json"];families=list(src["inputs.json"]["base_models"])
    assert len(families)==4
    target=np.empty((2,4,48,3,2))
    for ci,c in enumerate(CORPORA):
        registered=[row["index"] for row in src["inputs.json"]["dataset"]["documents"] if row["corpus"]==c]
        assert data["registered_document_ids"][c]==registered and len(set(registered))==48
        assert data["source_parquet_rows"][c]==[d["source_row"] for d in src["inputs.json"]["dataset"]["documents"] if d["corpus"]==c]
        for fi,fam in enumerate(families):
            case=data["cases"][fam+"/"+c];assert case["actions"]==frozen_actions(src,fam,c)
            true=old["scope_truth"][fam+"/"+c]["labels"]
            for pi,p in enumerate(POLICIES):
                name=case["actions"][p];values=np.asarray(case["models"][name],dtype=float).copy()
                assert values.shape==(48,2)
                assert math.isclose(values[:,0].mean(),true[name]["mean_word_nll"],abs_tol=3e-12,rel_tol=0)
                assert np.isin(values[:,1],[0,1]).all() and values[:,1].sum()==true[name]["word_hits"]
                values[:,1]*=100
                target[ci,fi,:,pi,:]=values
    # Six reported contrasts per document, retaining the same policy and checkpoint assignments.
    means=target.mean(axis=1)
    differences=np.stack([means[:,:,a,:]-means[:,:,b,:] for a,b in PAIRS],axis=2)
    unit="smol135/lambada";base=old["scope_truth"][unit];q="smol135-bartowski";winner="smol135-mradermacher"
    assert data["cases"][unit]["actions"]["qeval"]==q and old["decisions"][unit+"/all"]["strict_winner"]==winner
    signed=np.asarray(base["row_kl"][q])-np.asarray(base["row_kl"][winner])
    gamma=src["predictions.json"]["gamma"]
    rng=[np.random.Generator(np.random.PCG64(s)) for s in np.random.SeedSequence(SEED).spawn(2)]
    boot=np.empty((REPLICATES,3,2));kl_boot=np.empty(REPLICATES)
    for start in range(0,REPLICATES,1000):
        sl=slice(start,min(start+1000,REPLICATES))
        count=sl.stop-sl.start
        li,wi=[r.integers(0,48,size=(count,48)) for r in rng]
        boot[sl]=(differences[0,li].mean(axis=1)+differences[1,wi].mean(axis=1))/2
        kl_boot[sl]=signed[li].mean(axis=1)
    loo=[];omitted=[]
    for ci,c in enumerate(CORPORA):
        other=differences[1-ci].mean(axis=0)
        for j,idx in enumerate(data["source_parquet_rows"][c]):
            estimate=(np.delete(differences[ci],j,axis=0).mean(axis=0)+other)/2
            loo.append(estimate);omitted.append([c,idx])
    loo=np.stack(loo);policy_results={}
    for pi,(a,b) in enumerate(PAIRS):
        pair=POLICIES[a]+"_minus_"+POLICIES[b];report={}
        for mi,metric in enumerate(METRICS):
            estimates=loo[:,pi,mi]
            l=int(estimates.argmin());h=int(estimates.argmax())
            report[metric]=dict(observed=float(differences[:,:,pi,mi].mean()),descriptive_percentile_95=percentiles(boot[:,pi,mi]),
                                exact_leave_one_out_range=[float(estimates[l]),float(estimates[h])],
                                range_endpoint_omissions=[omitted[l],omitted[h]])
        policy_results[pair]=report
    kl_loo=np.array([np.delete(signed,j).mean() for j in range(48)])
    l=int(kl_loo.argmin());h=int(kl_loo.argmax())
    formal=src["predictions.json"]["tasks"][unit+"/all"]["progressive"]["trace"]["16"]["pairs"][q+"/"+winner]["interval"]
    return dict(status="Post-reveal descriptive sensitivity with all registered decisions and error classifications fixed.",
        settings=dict(seed=SEED,numpy=np.__version__,generator="two independent PCG64 streams, SeedSequence(seed).spawn(2)",
            replicates=REPLICATES,interval="2.5th and 97.5th marginal empirical percentiles, linear interpolation",
            sampling="Within each corpus draw 48 documents with replacement. All four checkpoints and all frozen policies share that corpus's draw. Equal corpus and checkpoint weights.",
            leave_one_out="Delete each of the 96 documents in turn from all four checkpoints within its corpus. Preserve one-half weight for each corpus.",
            interpretation="Conditional on these menus, fixed selected actions and the two empirical text panels. The documents were selected systematically. No model, corpus or winner is resampled or refitted."),
        policy_contrasts=policy_results,
        exact_leave_one_document_out=dict(omissions_corpus_and_source_parquet_row=omitted,
            contrast_order=list(policy_results),metric_order=list(METRICS),values=loo.tolist()),
        near_threshold=dict(unit=unit,direction="qeval-selected B minus the full-panel dense winner M, identities held fixed",
            observed=float(signed.mean()),gamma=gamma,observed_minus_gamma=float(signed.mean()-gamma),
            native_fixed_panel_hard_interval=formal,dense_fixed_panel_outward_interval=base["bounds"][q+"/"+winner],
            descriptive_percentile_95=percentiles(kl_boot),bootstrap_above_gamma=int((kl_boot>gamma).sum()),
            bootstrap_below_zero=int((kl_boot<0).sum()),replicates=REPLICATES,
            exact_leave_one_out_n=48,leave_one_out_above_gamma=int((kl_loo>gamma).sum()),leave_one_out_below_zero=int((kl_loo<0).sum()),
            exact_leave_one_out_range=[float(kl_loo[l]),float(kl_loo[h])],
            range_endpoint_removed_source_ids=[data["source_parquet_rows"]["lambada"][j] for j in [l,h]],
            leave_one_out_signed_by_lambada_source_order=kl_loo.tolist()),
        source_sha256=SOURCE_SHA)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,help="Verify original array bytes and re-extract the two document metrics.")
    p.add_argument("--write",action="store_true",help="Write the post-reveal artifact. Requires original raw files.")
    a=p.parse_args();src=sources()
    if a.write and a.raw is None:p.error("--write requires --raw")
    existing=json.loads(REPORT.read_bytes()) if REPORT.exists() else None
    data=extract(a.raw,src) if a.raw else existing["document_data"]
    result=dict(analysis=analyze(data,src),document_data=data)
    if a.write:
        REPORT.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf8")
    elif result!=existing:raise ValueError("Sensitivity replay differs from stored report.")
    print(json.dumps(result["analysis"]["policy_contrasts"],indent=2))
    print({k:v for k,v in result["analysis"]["near_threshold"].items() if k!="leave_one_out_signed_by_lambada_source_order"})

