"""Recompute both registered denominators, policy actions, costs and label summaries with the standard library."""
import argparse
from collections import Counter
import hashlib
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


def pick(interval,names,cheap):
    lo,hi=interval;assert lo<=hi
    good=[n for n,u in zip(names,(hi,-lo)) if u<=1e-4]
    return good,cheap if cheap in good else good[0] if good else None


def close(a,b):
    return math.isclose(a,b,rel_tol=3e-13,abs_tol=3e-14)


def sensitivity(docs,tasks):
    fp=read(HERE/"sensitivity-predictions.json");dr=read(HERE/"sensitivity-results.json")
    assert dr["secondary_prediction_lock"]==sha(HERE/"sensitivity-predictions.json")
    assert fp["registration"]==dr["registration"]==sha(HERE/"SENSITIVITY.md")
    for task,rec in dr["tasks"].items():
        if rec.get("status")=="failed":continue
        pred=fp["tasks"][task];truth=tasks[task]["scopes"]["primary"]["truth"]
        a,b=rec["files"]
        assert rec["row_differences"]==[x-y for x,y in zip(truth["row_kl"][a],truth["row_kl"][b])]
        assert rec["row_ids"]==pred["row_ids"]==[d["index"] for d in docs]
        for source in (pred,rec):
            R=source["row_intervals"]
            for mode,n in (("delete_document",96),("delete_window",8)):
                cases=source["deletions"][mode];ss=Counter();bb=Counter()
                assert len(cases["runs"])==n
                for j,test in enumerate(cases["runs"]):
                    skip=[j] if n==96 else list(range(12*j,12*j+12))
                    assert test["removed_indices"]==[docs[i]["index"] for i in skip]
                    keep=[i for i in range(96) if i not in skip]
                    H=[math.nextafter(math.nextafter(math.fsum(R[i][t] for i in keep),d)/len(keep),d)
                       for t,d in ((0,-math.inf),(1,math.inf))]
                    assert H==test["interval"];lo,hi=H
                    s="positive" if lo>0 else "negative" if hi<0 else "zero" if lo==hi==0 else "unresolved"
                    bnd="above" if lo>.0001 else "below" if hi<-.0001 else "within" if lo>=-.0001 and hi<=.0001 else "unresolved"
                    assert (s,bnd)==(test["sign"],test["band"]);ss[s]+=1;bb[bnd]+=1
                    if source is rec:assert test["center"]==math.fsum(rec["row_differences"][i] for i in keep)/len(keep)
                assert dict(ss)==cases["sign_counts"] and dict(bb)==cases["band_counts"]


def main(raw):
    inp=read(HERE/"inputs.json");pre=read(HERE/"preflight.json");pred=read(HERE/"predictions.json");res=read(HERE/"results.json")
    docs=inp["dataset"]["documents"]
    assert [d["index"] for d in docs]==[(2*j+1)*5153//192 for j in range(96)]
    assert len({d["text_sha256"] for d in docs})==96 and len(inp["catalogs"])==4
    assert sum(x["role"]!="out-of-frame" for r in inp["catalogs"] for x in r["files"])==10
    assert pre["manifest_sha256"]==sha(HERE/"inputs.json")==pred["inputs"]
    assert pred["preflight"]==sha(HERE/"preflight.json") and pred["reader"]==sha(HERE/"reader.py") and res["predictions_sha256"]==sha(HERE/"predictions.json")
    assert set(pred["tasks"])==set(res["tasks"])==set(pre["tasks"])=={k+"/"+v for k in ("danube","olmo") for v in ("Q4_K_S","Q4_K_M")}
    cases={"primary":[],"secondary":[]}
    for task,p in pred["tasks"].items():
        r=res["tasks"][task]
        assert p["status"]==r["status"]
        if p["status"]!="ok":
            print(task,"failed",p.get("reasons"));continue
        assert set(p["scopes"])==set(r["scopes"])=={"primary",*(f"window-{j:02d}" for j in range(1,9))}
        for sid,f in p["scopes"].items():
            q=r["scopes"][sid];t=q["truth"];o=q["outcomes"];names=f["names"]
            cheap=min(names,key=lambda n:(f["qeval"]["means"][n],n));assert f["qeval"]["pick"]==cheap
            assert f["n"]==(96 if sid=="primary" else 12) and f["qeval"]["bytes"]==1540*f["n"]
            for k in names:
                assert len(t["row_kl"][k])==f["n"] and close(t["means"][k],math.fsum(t["row_kl"][k])/f["n"])
            tru=min(names,key=lambda n:(t["means"][n],n));assert t["point_winner"]==tru
            assert all(close(t["regrets"][n],t["means"][n]-t["means"][tru]) for n in names)
            actual=t["means"][names[0]]-t["means"][names[1]];l,h=t["interval"];assert l<=actual<=h
            qualified,_=pick(t["interval"],names,tru);assert qualified==t["adequate"]
            for mode in ("maximum","dual"):
                s=f[mode];first=None;prev=None
                for bit in (4,6,8,12,16):
                    z=s["stages"][str(bit)];L,H=z["interval"];assert L<=l<=h<=H and (prev is None or prev[0]<=L<=H<=prev[1]);prev=(L,H)
                    allowed,chosen=pick(z["interval"],names,cheap)
                    assert (allowed,chosen)==(z["adequate"],z["pick"])
                    expected=44+8*f["n"]+f["n"]*sum((f["v"]*w+7)//8 for w in {4:[4],6:[4,2],8:[4,2,2],12:[4,2,2,4],16:[4,2,2,4,4]}[bit])
                    assert z["bytes"]==expected
                    if chosen is not None and first is None:first=bit
                assert first==s["first_bits"] and s["pick"]==s["stages"][str(first or 16)]["pick"]
            full=f["direct"];lo,hi=full["interval"];assert lo<=l<=h<=hi and pick(full["interval"],names,cheap)==(full["adequate"],full["pick"])
            assert full["bytes"]==44+f["n"]*(8+2*(f["v"]+f["v"]%2))
            assert f["cap"]==f["qeval"]["bytes"]+full["bytes"]
            final=f["dual"]["pick"];extra=final is None
            assert o["primary_pick"]==final and o["events"]["in_budget_material_correction"]==(cheap not in qualified and final in qualified)
            assert o["events"]["in_budget_good_release"]==(final in qualified)
            assert o["events"]["in_budget_bad_release"]==(final is not None and final not in qualified)
            assert o["events"]["extra_purchase"]==extra and o["events"]["in_budget_abstain"]==extra
            assert t["teacher_bytes"]==128+4*f["n"]*f["v"]
            assert o["teacher_bytes"]["primary"]==f["qeval"]["bytes"]+f["dual"]["native_bytes"]<=f["cap"]
            assert o["teacher_bytes"]["with_extra"]==o["teacher_bytes"]["primary"]+extra*t["teacher_bytes"]
            assert o["teacher_bytes"]["direct"]==f["cap"]
            adequate=cheap in qualified;after=final or t["fallback_pick"]
            assert o["events"]=={"qeval_strict_error":cheap!=tru,"qeval_material_error":not adequate,
                "stock_material_error":full["stock_pick"] not in qualified,"above_four":f["dual"]["first_bits"]!=4,
                "adequate_default_withheld_at_four":adequate and cheap not in f["dual"]["stages"]["4"]["adequate"],
                "changed_adequate":final is not None and final!=cheap and adequate,
                "in_budget_material_correction":not adequate and final in qualified,"in_budget_bad_release":final is not None and final not in qualified,
                "in_budget_good_release":final in qualified,"in_budget_abstain":extra,"unnecessary_escalation":adequate and f["dual"]["first_bits"]!=4,
                "extra_purchase":extra,"extra_material_correction":extra and not adequate and after in qualified,
                "contingent_unresolved":after is None,"contingent_bad_release":after is not None and after not in qualified,
                "maximum_only_abstain":f["maximum"]["pick"] is None,"direct_abstain":full["pick"] is None}
            base=f["common_seconds"];query=f["qeval"]["seconds"];prep=f["preparation_seconds"]
            expected={"qeval_only":base+query,"stock_only":base+full["stock_seconds"],
                      "maximum":base+query+prep+f["maximum"]["native_seconds"],"primary":base+query+prep+f["dual"]["native_seconds"],
                      "direct":base+query+prep+full["seconds"],"extra_if_needed":t["seconds"] if extra else 0}
            assert all(close(o["seconds"][k],v) for k,v in expected.items())
            for n,g in q["observed_answer"].items():
                if g["documents"]:
                    assert 0<=g["word_hits"]<=g["documents"]<=f["n"]
                    assert close(g["word_accuracy"],g["word_hits"]/g["documents"]) and close(math.log(g["word_perplexity"]),g["mean_word_nll"])
                    assert close(g["mean_word_nll"]*g["documents"],g["token_nll"]*g["held_out_tokens"])
            cases["primary" if sid=="primary" else "secondary"].append(o)
        for n in p["scopes"]["primary"]["names"]:
            reconstructed=[v for i in range(1,9) for v in r["scopes"][f"window-{i:02d}"]["truth"]["row_kl"][n]]
            assert reconstructed==r["scopes"]["primary"]["truth"]["row_kl"][n]
        x=r["scopes"]["primary"]["outcomes"];print(task,x["qeval_pick"],x["primary_pick"],x["qeval_regret"],x["teacher_bytes"]["primary"])
    for k,arr in cases.items():
        s=res["summary"][k];assert len(arr)==s["complete"] and s["registered"]==(4 if k=="primary" else 32)
        for col in ("events","teacher_bytes","seconds"):
            c=Counter()
            for q in arr:c.update(q[col])
            assert set(c)==set(s[col]) and all(close(v,s[col][i]) for i,v in c.items())
    sensitivity(docs,res["tasks"])
    if raw:
        index=read(HERE/"raw-index.json")["files"]
        for name,data in index.items():
            path=raw/name
            assert path.stat().st_size==data["bytes"] and sha(path)==data["sha256"],name
    print("Verified the primary task list and all secondary decisions.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--raw",type=Path)
    main(p.parse_args().raw)

