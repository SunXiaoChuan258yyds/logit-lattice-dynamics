"""Clean standard-library replay of registration, action choices, cost, and dense outcomes."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_bytes())
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):h.update(b)
    return h.hexdigest()


def check_raw_outputs(raw,inv,res):
    import numpy as np
    for fam in inv["base_models"]:
        if not (raw/fam/"tokens.json").exists():continue
        tokens=json.loads((raw/fam/"tokens.json").read_bytes())
        for corpus,offset in (("lambada",0),("wiki",48)):
            key=fam+"/"+corpus
            if key not in res["scope_truth"]:continue
            archived=res["scope_truth"][key];names=list(archived["means"]);teacher=fam+"-teacher"
            results={n:[] for n in [teacher,*names]}
            for row in tokens[offset:offset+48]:
                cache={}
                for n in results:
                    z=np.load(raw/fam/"capture"/n/(str(row["index"])+".npy"),allow_pickle=False).astype(np.float64)
                    # Rowwise log-sum-exp with the shift restored before subtraction.
                    maximum=np.max(z,axis=1)
                    normal=maximum+np.log(np.sum(np.exp(z-maximum[:,None]),axis=1))
                    cache[n]=z-normal[:,None]
                lp=cache[teacher][0];prob=np.exp(lp)
                labs=row["full"][len(row["context"]):] if row["aligned"] else []
                for n,logp in cache.items():
                    kl=float(np.sum(prob*(lp-logp[0])))
                    loss=-sum(float(logp[i,y]) for i,y in enumerate(labs))
                    hit=bool(labs) and all(int(np.argmax(logp[i]))==y for i,y in enumerate(labs))
                    results[n].append((kl,loss,hit,len(labs)))
            for suffix,a,b in [("",0,48),("-1",0,16),("-2",16,32),("-3",32,48)]:
                t=res["scope_truth"][key+suffix]
                for n,rows in results.items():
                    seg=rows[a:b]
                    if n!=teacher:
                        assert np.allclose([x[0] for x in seg],t["row_kl"][n],atol=3e-12,rtol=0),(key,n)
                    count=sum(x[3]>0 for x in seg);real=t["labels"][n]
                    assert count==real["documents"] and sum(x[3] for x in seg)==real["held_out_tokens"]
                    assert sum(x[2] for x in seg)==real["word_hits"]
                    assert math.isclose(sum(x[1] for x in seg)/count,real["mean_word_nll"],abs_tol=3e-12,rel_tol=0)


def main(raw=None):
    inv=read("inputs.json");fore=read("predictions.json");res=read("results.json")
    info=read("preflight.json");cost=read("costs.json");idx=read("raw-index.json")
    assert sha(HERE/"inputs.json")==fore["binding"]["inputs"]==info["inputs"]==cost["inputs"]
    assert sha(HERE/"predictions.json")==res["predictions_sha256"]==cost["predictions"]
    assert sha(HERE/"results.json")==cost["results"]
    assert sha(HERE/"read_packets.py")==fore["binding"]["reader"] and sha(HERE/"study.py")==fore["binding"]["shared"]
    files={f["id"]:f for r in inv["catalogs"] for f in r["files"] if f["role"]!="out-of-frame"}
    assert len(files)==16 and all(x["bytes"]<=400000000 for x in files.values() if x["role"]=="candidate")
    d=inv["dataset"]["documents"]
    assert len(d)==len({x["index"] for x in d})==96
    assert len({x["article_title_row"] for x in d[48:]})==48
    old={x["index"] for x in json.loads((HERE.parent/"external-tasks/inputs.json").read_bytes())["dataset"]["documents"]}
    assert old.isdisjoint({x["index"] for x in d[:48]})
    assert Counter(x["corpus"] for x in d)=={"wiki":48,"lambada":48}
    assert len(fore["tasks"])==128 and fore["tasks"].keys()==res["decisions"].keys()
    widths=(4,6,8,12,16);gamma=fore["gamma"]
    for k,r in fore["tasks"].items():
        out=res["decisions"][k]
        if r["status"]!="ok":
            assert out==r;continue
        names=r["names"];q=r["qeval"];truth=res["scope_truth"][k.rsplit("/",1)[0]]
        vals={n:math.fsum(truth["row_kl"][n])/len(truth["row_kl"][n]) for n in names}
        assert all(math.isclose(vals[n],truth["means"][n],rel_tol=1e-13,abs_tol=1e-15) for n in names)
        win=min(names,key=lambda n:(vals[n],n));minval=vals[win]
        assert win==out["strict_winner"] and sorted(n for n in names if vals[n]-minval<=gamma)==out["adequate"]
        assert q["pick"]==min(names,key=lambda n:(q["means"][n],n))
        assert q["bytes"]==1540*len(truth["row_kl"][win])
        cert=r["progressive"];trace=cert["trace"];first=None
        for w,s in [*[(str(w),trace[str(w)]) for w in widths if str(w) in trace],("direct",r["direct"])]:
            upp={n:0. for n in names}
            for (a,b) in itertools.combinations(names,2):
                key=a+"/"+b;l,h=s["pairs"][key]["interval"];tl,th=truth["bounds"][key]
                assert l<=tl<=vals[a]-vals[b]<=th<=h
                upp[a]=max(upp[a],h);upp[b]=max(upp[b],-l)
            assert upp==s["upper_regret"]
            good=[n for n in names if upp[n]<=gamma];pick=q["pick"] if q["pick"] in good else min(good,key=lambda n:(upp[n],n)) if good else None
            assert pick==s["pick"] and good==s["adequate"]
            if w!="direct" and good:
                assert first is None
                first=int(w)
        assert cert["bits"]==(first or 16) and cert["pick"]==trace[str(cert["bits"])]["pick"]
        n=len(truth["row_kl"][win]);v=info["files"][win]["vocab"]
        assert cert["teacher_bytes"]==q["bytes"]+44+8*n+sum(n*((v*s+7)//8) for w,s in zip(widths,(4,2,2,4,4)) if w<=cert["bits"])
        assert r["direct"]["teacher_bytes"]==r["cap"]==q["bytes"]+44+n*(8+2*(v+v%2))>=cert["teacher_bytes"]
        for w in widths:
            m=r["midpoints"][str(w)];assert m["pick"]==min(names,key=lambda n:(m["scores"][n],n))
        for policy,val in out["policies"].items():
            x=val["pick"]
            if x is None:assert val["material"] is None;continue
            assert math.isclose(val["regret"],vals[x]-minval,abs_tol=1e-15)
            assert val["material"]==(val["regret"]>gamma)
            assert (val["word_hits"],val["documents"],val["mean_word_nll"])==tuple(truth["labels"][x][j] for j in ["word_hits","documents","mean_word_nll"])
        assert out["policies"]["matched_midpoint"]["pick"]==r["midpoints"][str(cert["bits"])]["pick"]
    for group,count in dict(primary_triple=8,primary_binary=24,secondary_triple=24,secondary_binary=72).items():
        tab=res["summary"][group];assert count==tab["registered"]
        keys=[k for k,r in res["decisions"].items() if r["status"]=="ok" and ("primary" in group)==("-" not in k.split("/")[1]) and ("triple" in group)==k.endswith("/all")]
        assert len(keys)==tab["complete"]
        for policy,x in tab["policies"].items():
            vs=[res["decisions"][k]["policies"][policy] for k in keys]
            assert x["mistakes"]==sum(v["material"] is True for v in vs)
            assert x["released"]==sum(v["pick"] is not None for v in vs)
            assert x["abstain"]==len(keys)-x["released"]
        for policy,m in [("certified","progressive"),("qeval","qeval"),("stock","stock"),("direct","direct")]:
            assert tab["billing"][policy]["teacher_bytes"]==sum(fore["tasks"][k][m]["bytes" if m=="qeval" else "teacher_bytes"] for k in keys)
    assert sum(f["bytes"] for f in files.values())==cost["source_download_bytes"]==cost["model_bytes"]
    assert idx["bytes"]==sum(v["bytes"] for v in idx["files"].values())
    if raw:
        for n,x in idx["files"].items():
            f=raw/n
            assert f.stat().st_size==x["bytes"] and sha(f)==x["sha256"],n
        check_raw_outputs(raw,inv,res)
    print("Verified 16 file identities, 96 document identifiers, 128 registered decisions, physical budgets and dense outcomes.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--raw",type=Path);main(p.parse_args().raw)

