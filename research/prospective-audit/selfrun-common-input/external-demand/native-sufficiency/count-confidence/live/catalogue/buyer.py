"""Candidate-only exhaustive catalogue reader for the single fixed 383-row owner message."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
CONF=HERE.parents[1]
sys.path.insert(0,str(CONF))
from certificate import GAMMA,exact,interval
from reader import AuditedInputs,CROSS,PAIRS,RAW,kernel,native_array_pair

NAMES=sorted(n for pair in PAIRS for n in pair)


def value(r):
    return F(int(r["numerator"]),int(r["denominator"]))


def run():
    message=HERE.parent/"first.qcert"
    audit=AuditedInputs()
    audit.allowed={message.resolve()}
    files={};bindings={};pairwise={}
    with TemporaryDirectory(prefix="catalogue-manifests-") as workspace,kernel() as (_,normalizer,meta):
        for name in NAMES:
            source=CROSS/"forwards"/(name+".json")
            audit.allowed.add(source.resolve())
            record=json.loads(source.read_bytes())
            a,=[x.copy() for x in record["arrays"] if x["chunk"]==147]
            assert a["positions"]==list(range(384,767)) and a["shape"]==[383,248320]
            a["chunk"]=0
            array=RAW/"candidate-rows"/name/a["file"]
            audit.allowed.add(array.resolve())
            manifest=Path(workspace)/(name+".json")
            manifest.write_bytes(json.dumps({"arrays":[a]}).encode())
            files[name]=(manifest,array.parent)
            bindings[name]=dict(gguf_sha256=record["weight"]["sha256"],candidate_sha256=a["sha256"],original_chunk=147)
        for first,second in combinations(NAMES,2):
            receipt=native_array_pair(message,*files[first],*files[second],normalizer)
            assert receipt["rows"]==383
            method=receipt["methods"]["vocabulary_mean"]
            point=value(method["estimate"]);norm2=value(method["sum_squared_coefficients"])
            guard=value(receipt["machine_guard"])
            ci=interval(point,norm2,guard,383,15)
            pairwise[first+"/"+second]=dict(estimate=exact(point),sum_squared_coefficients=exact(norm2),machine_guard=exact(guard),
                                      lower=ci["lower"],upper=ci["upper"],sampling_radius=ci["sampling_radius"])
            print("computed",first,second,flush=True)
    origin=NAMES[0]
    scores={origin:F(0),**{n:-value(pairwise[origin+"/"+n]["estimate"]) for n in NAMES[1:]}}
    for first,second in combinations(NAMES,2):assert value(pairwise[first+"/"+second]["estimate"])==scores[first]-scores[second]
    def upper(w,r):
        return value(pairwise[w+"/"+r]["upper"]) if w<r else -value(pairwise[r+"/"+w]["lower"])
    menus=[]
    for size in range(1,7):
        for s in combinations(NAMES,size):
            chosen=min(s,key=lambda n:(scores[n],n))
            margins={n:upper(chosen,n) for n in s if n!=chosen}
            worst=max([F(0),*margins.values()])
            menus.append(dict(menu=list(s),selected=chosen,strict=all(v<0 for v in margins.values()),gamma=worst<=GAMMA,
                              excess_upper=exact(worst),opponent_upper={n:exact(v) for n,v in margins.items()}))
    seen=audit.record()
    assert len(seen)==13 and len(pairwise)==15 and len(menus)==63
    return dict(registration="793de654d42d7b0531ec316c355c6f22426ee3d4",family=15,center="vocabulary_mean",
                first_qcert_sha256=sha256(message.read_bytes()).hexdigest(),bytes=message.stat().st_size,rows=383,
                runtime=meta,bindings=bindings,audited_study_inputs=seen,additive_gauge=origin,
                additive_scores={n:exact(v) for n,v in scores.items()},pairs=pairwise,menus=menus)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE/"buyer.json")
    a=p.parse_args();data=run()
    with a.out.open("xb") as f:f.write((json.dumps(data,indent=2)+"\n").encode())
