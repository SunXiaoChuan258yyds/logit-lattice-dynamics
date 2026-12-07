"""Verify the compact dated record; --raw additionally recomputes every KL and token observation."""
import argparse
import hashlib
from itertools import combinations,permutations
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):h.update(b)
    return h.hexdigest()


def audit():
    pred=read(HERE/"predictions.json");result=read(HERE/"results.json");src=read(HERE/"sources.json")
    assert result["prediction_sha256"]==sha(HERE/"predictions.json")
    assert (pred["source_sha256"],pred["rows_sha256"],pred["protocol_sha256"])==tuple(sha(HERE/n) for n in ("sources.json","rows.json","PROTOCOL.md"))
    for name,d in pred["code_sha256"].items():assert sha(HERE/name)==d
    qdate=src["public_datasets"]["jyohukuchan/qwen3.5-0.8b-bf16-logits"]["utc"]
    gdate=src["onnx_archives"][-1]["utc"]
    for fam,allfiles in src["candidates"].items():
        for n,s in allfiles.items():assert s["utc"]>(qdate if fam=="qwen" else gdate)
    q=src["candidates"]["qwen"]
    assert q["andy"]["sha256"]==q["emee"]["sha256"]
    assert len({q[n]["sha256"] for n in ("athithya","kjarni","llamapal")})==1
    menu_count=0;obs=0
    for key,p in pred["scopes"].items():
        a,b=p["indices"];n=b-a;tr=result["scopes"][key]["truth"]
        for k,v in tr["row_KL"].items():
            assert len(v)==n and math.isclose(math.fsum(v)/n,tr["means"][k],abs_tol=2e-14)
            assert len([w for w in tr["row_next_nll"][k] if w is not None])==tr["label_count"]
        assert tr["candidate_bytes"]==sum(t["bytes"] for v in tr["candidate_inputs"].values() for t in v)
        runs=[tr]+([result["scopes"][key]["primary_known_sender"]] if "primary_known_sender" in result["scopes"][key] else [])
        for run in runs:
            names=sorted(run["means"]);orders=list(permutations(names));order=sorted(names,key=lambda k:(run["means"][k],k))
            assert list(orders[int.from_bytes(bytes.fromhex(run["payload_hex"]),"big")])==order==run["order"]
            assert run["rank_only_sender"]["order"]==order
            assert run["bits"]==(len(orders)-1).bit_length() and run["menus_decoded"]==2**len(names)-1
        for k,m in p["menus"].items():
            dec=result["scopes"][key]["decisions"][k];assert dec["status"]==m["status"];menu_count+=1
            if m["status"]!="ok":continue
            names=m["names"];best=min(names,key=lambda x:(tr["means"][x],x))
            assert dec["best"]==best
            assert m["qeval"]==min(names,key=lambda x:(p["qeval"]["means"][x],x))
            assert m["native_point"]==min(names,key=lambda x:(p["native_point"][x],x))
            for width,stage in list(m["trace"].items())+[("direct",m["direct"])]:
                upper={x:0. for x in names}
                for l,r in combinations(sorted(names),2):
                    line=p["pairs"][l+"/"+r]
                    lo,hi=(line["direct"] if width=="direct" else line["curve"][width])["interval"]
                    u,v=tr["intervals"][l+"+"+r];assert lo<=u<=v<=hi
                    upper[l]=max(upper[l],hi);upper[r]=max(upper[r],-lo)
                good=sorted(x for x in names if upper[x]<=1e-4)
                want=m["qeval"] if m["qeval"] in good else (min(good,key=lambda x:(upper[x],x)) if good else None)
                assert want==stage["pick"] and good==sorted(stage["adequate"])
                if want:assert tr["means"][want]-tr["means"][best]<=1e-4
        obs+=n
    return dict(lookup_listings=14,menus=menu_count,scope_rows_including_reuse=obs,
                distinct_source_positions=176,prediction_sha256=sha(HERE/"predictions.json"))


def rawcheck():
    import numpy as np
    from archive import FILES,WORK
    from teacher import original
    from capture_late import inputs
    targets=read(HERE/"results.json")["scopes"];teachers=original();maximum=0.;tested=0
    for fam,names in FILES.items():
        full=targets[fam+"/all"]["truth"]
        for n in names:
            if n not in full["means"]:continue
            off=0
            for case,tokens,positions in inputs(fam):
                rows=np.load(WORK/"capture"/(fam+"-"+n)/(case+".npy"),allow_pickle=False)
                for row,pos in zip(rows,positions):
                    cls,position,arch=teachers[fam][off]
                    assert (cls,position)==(case,pos)
                    y=arch.astype(float);x=row.astype(float)
                    y-=np.logaddexp.reduce(y);x-=np.logaddexp.reduce(x)
                    kl=float(np.inner(np.exp(y),y-x))
                    err=abs(kl-full["row_KL"][n][off]);maximum=max(maximum,err);assert err<2e-9
                    if pos+1<len(tokens):
                        word=tokens[pos+1]
                        assert abs(-x[word]-full["row_next_nll"][n][off])<2e-9
                        assert int(np.argmax(row)==word)==full["row_top1"][n][off]
                    off+=1;tested+=1
    return dict(candidate_positions=tested,max_abs_KL_disagreement=maximum)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--raw",action="store_true");a=parser.parse_args()
    record=audit()
    if a.raw:record["independent_raw"]=rawcheck()
    print(json.dumps(record,indent=2))
