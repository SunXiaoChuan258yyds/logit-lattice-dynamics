"""Evaluate the sealed one-file strategy using the independent 32-block panel only."""
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def evaluate():
    frozen = HERE/"frozen.json"
    fit = read(frozen)["menus"][3]
    truth = HERE.parent/"results.json"
    results = read(truth)
    probs = list(map(Q, fit["probabilities"]))
    names = fit["files"]
    assert len(names)==3 and min(probs)>=0 and sum(probs)==1
    blocks = results["blocks"]
    assert len(blocks)==len({b["chunk"] for b in blocks})==32
    rows = [{a:Q(b["means"][a]) for a in names} for b in blocks]
    avg = {a:sum(row[a] for row in rows)/len(rows) for a in names}
    oracle = sum(min(row.values()) for row in rows)/len(rows)
    fixed = min(avg.values())
    policies = []
    for label, weights in [(a, [Q(i==j) for i in range(3)]) for j,a in enumerate(names)]+[("frozen lottery",probs)]:
        mix = [sum(w*row[a] for w,a in zip(weights,names)) for row in rows]
        excess = [v-min(row.values()) for v,row in zip(mix,rows)]
        mean = sum(mix)/len(rows)
        policies.append(dict(policy=label,mean_native=str(mean),versus_best_fixed=str(mean-fixed),
            mean_versus_local=str(mean-oracle),worst_versus_local=str(max(excess)),
            worst_blocks=[b["chunk"] for b,x in zip(blocks,excess) if x==max(excess)]))
    return dict(design="49230c1",frozen_commit="3d95b7c",training_n=16,test_n=len(rows),
                frozen_sha256=sha256(frozen.read_bytes()).hexdigest(),test_sha256=sha256(truth.read_bytes()).hexdigest(),
                policies=policies)


if __name__=="__main__":
    result=evaluate()
    path=HERE/"transfer.json"
    blob=(json.dumps(result,indent=2)+"\n").encode()
    if path.exists():
        assert path.read_bytes()==blob
    else:
        path.write_bytes(blob)
    for row in result["policies"]:
        print(row["policy"],float(Q(row["versus_best_fixed"])),float(Q(row["worst_versus_local"])))
