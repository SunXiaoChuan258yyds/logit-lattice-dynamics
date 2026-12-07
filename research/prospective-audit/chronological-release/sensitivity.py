"""Descriptive paired sensitivity for the one post-reveal Qwen correction and the primary winner."""
import argparse
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def read(p):return json.loads((HERE/p).read_bytes())
def measure(arr,draw):
    loo=(arr.sum(axis=0)-arr)/(len(arr)-1)
    simulated=np.concatenate([arr[x].mean(axis=1) for x in np.array_split(draw,100)])
    return dict(mean=arr.mean(axis=0).tolist(),paired_percentiles_95=np.quantile(simulated,[.025,.975],axis=0).T.tolist(),
                leave_one_range=np.stack([loo.min(axis=0),loo.max(axis=0)],axis=1).tolist(),leave_one_KL_above_gamma=int(np.sum(loo[:,0]>.0001)))
def calc():
    t=read("results.json")["scopes"]["qwen/all"]["truth"];rows=read("rows.json")["qwen"]
    assert len(rows)==21 and all(len(r["positions0"])==8 for r in rows)
    assert all(r["case"].startswith("wiki") for r in rows[11:]) and all(not r["case"].startswith("wiki") for r in rows[:11])
    rng=np.random.default_rng(20261208)
    draw=np.concatenate([rng.integers(0,11,(100000,11)),rng.integers(11,21,(100000,10))],axis=1)
    out={}
    for loser,winner in (("oldcard","bug"),("bug","vultr")):
        data=[]
        for name in ("row_KL","row_next_nll","row_top1"):
            a=t[name][loser];b=t[name][winner]
            assert len(a)==len(b)==168 and all(x is not None for x in a+b)
            data.append((np.array(a,dtype=float)-np.array(b,dtype=float)).reshape(21,8).mean(axis=1))
        out[loser+"-"+winner]=measure(np.column_stack(data),draw)
    return dict(unit="21 original sequence IDs, 11 non-Wiki and 10 Wiki, eight positions per ID",
                columns=["KL(first)-KL(second)","next-token NLL(first)-NLL(second)","top-1(first)-top-1(second)"],
                draws=100000,seed=20261208,post_reveal=True,cases=out)
if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("--write",action="store_true");args=cli.parse_args()
    d=calc();p=HERE/"sensitivity.json"
    if args.write:p.write_bytes((json.dumps(d,indent=2)+"\n").encode())
    else:assert d==read("sensitivity.json")
    print(json.dumps(d["cases"]))
