"""Five prespecified external contrasts with one shared paired document bootstrap."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from selection import CHOICES, FAMILIES, digest_file, save


def evaluate(manifest_file,score_file,output):
    manifest=json.loads(manifest_file.read_bytes())
    ids=[r["id"] for r in manifest["articles"]]
    if len(ids)!=128 or len(set(ids))!=128 or manifest["locked_choices"]!=CHOICES:
        raise ValueError("Wrong transfer sample or initial actions")
    with score_file.open(encoding="utf8",newline="") as f:
        records=list(csv.DictReader(f))
    values={(r["family"],r["model"],r["id"]):(float(r["forward_kl"]),float(r["nll_127"])) for r in records}
    if len(records)!=len(values) or len(records)!=128*(5+4):
        raise ValueError("Duplicate, incomplete, or extraneous document observations")
    keys=[]
    diff=[]
    means={}
    for family in FAMILIES:
        names=manifest["original_captures"][family]["names"]
        panel={m:np.array([values[family,m,i] for i in ids]) for m in ["teacher",*names]}
        if not all(np.isfinite(arr).all() and arr.shape==(128,2) for arr in panel.values()):
            raise ValueError("Nonfinite paired result")
        means[family]={m:{"mean_forward_kl":float(v[:,0].mean()),"mean_actual_token_nll":float(v[:,1].mean())}
                       for m,v in panel.items()}
        for rival in sorted(n for n in names if n!=CHOICES[family]):
            keys.append((family,CHOICES[family],rival))
            diff.append(panel[CHOICES[family]]-panel[rival])
    if len(keys)!=5:
        raise ValueError("Five fixed comparisons required for the stated confidence correction")
    differences=np.stack(diff,axis=1)
    rng=np.random.Generator(np.random.PCG64(2026120717))
    indices=rng.integers(0,128,size=(10000,128))
    frequency=np.zeros((10000,128),dtype=np.int16)
    np.add.at(frequency,(np.arange(10000)[:,None],indices),1)
    draws=(frequency.astype(float)@differences.reshape(128,10)/128).reshape(10000,5,2)
    results=[]
    for j,(family,action,rival) in enumerate(keys):
        upper=float(np.quantile(draws[:,j,0],.99,method="linear"))
        results.append({"family":family,"action":action,"rival":rival,"KL_difference":float(differences[:,j,0].mean()),
                        "KL_one_sided_99pct_upper":upper,"within_tolerance":upper<=.0001,
                        "NLL_difference":float(differences[:,j,1].mean()),
                        "NLL_two_sided_95pct":np.quantile(draws[:,j,1],[.025,.975],method="linear").tolist()})
    family_max={f:max(r["KL_one_sided_99pct_upper"] for r in results if r["family"]==f) for f in FAMILIES}
    report={"manifest_sha256":digest_file(manifest_file),"scores_sha256":digest_file(score_file),
            "seed":2026120717,"draws":10000,"article_resamples_shared_across_families":True,
            "gamma":.0001,"n":128,"family_one_sided_confidence_nominal":.95,"comparisons":results,
            "family_max_KL_upper":family_max,"family_gate":{f:v<=.0001 for f,v in family_max.items()},
            "transfer_gate":all(v<=.0001 for v in family_max.values()),"model_means":means}
    save(output/"transfer-results.json",report)
    with (output/"paired-differences.csv").open("w",encoding="utf8",newline="") as stream:
        w=csv.writer(stream,lineterminator="\n")
        w.writerow(["article_id","family","action","rival","forward_kl_difference","true_text_nll_difference"])
        for i,doc in enumerate(ids):
            for j,key in enumerate(keys):
                w.writerow([doc,*key,*differences[i,j]])
    return report


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","scores","output"):
        ap.add_argument("--"+key,type=Path,required=True)
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    evaluate(args.manifest,args.scores,args.output)
