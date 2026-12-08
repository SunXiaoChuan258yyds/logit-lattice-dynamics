"""Replay registered classification, releases, and (optionally) whole-batch prices in pure Python."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/(name+".json")).read_bytes())


def classification(pairs):
    c = Counter(("TP" if y else "FP") if p else ("FN" if y else "TN") for p,y in pairs)
    tp,fp,tn,fn = [c[k] for k in ("TP","FP","TN","FN")]
    div = lambda n,d: n/d if d else None
    return dict(TP=tp, FP=fp, TN=tn, FN=fn, accuracy=div(tp+tn,len(pairs)),
                precision=div(tp,tp+fp),recall=div(tp,tp+fn))


def rankcorr(x,y):
    def ranks(a):
        s = sorted(a)
        return [(s.index(v)+len(s)-1-s[::-1].index(v))/2 for v in a]
    x,y = ranks(x),ranks(y)
    mx,my = sum(x)/len(x),sum(y)/len(y)
    x,y = [v-mx for v in x],[v-my for v in y]
    den = math.sqrt(sum(v*v for v in x)*sum(v*v for v in y))
    return sum(a*b for a,b in zip(x,y))/den if den else None


def summarize(block):
    preds = {k:[] for k in ["teacher","never","chronological","file_only"]}
    coverage = Counter()
    states = {"cross":Counter(),"within":Counter()}
    menuclass = {}
    score, observed = [], []
    for doc in block:
        true, forecast, chrono = doc["mixed"]>doc["pure"], doc["pred"], doc["chrono"]
        score.append(doc["score"])
        observed.append(doc["mixed"]-doc["pure"])
        for key, pred in [("teacher",forecast),("never",False),("chronological",chrono),("file_only",True)]:
            preds[key].append((pred,true))
        for name, val in [("teacher",doc["mixed"] if forecast else doc["pure"]),
                          ("chronological",doc["mixed"] if chrono else doc["pure"]),
                          ("always_pure",doc["pure"]),("always_mixed",doc["mixed"]),
                          ("best_per_document",max(doc["pure"],doc["mixed"]))]:
            coverage[name]+=val
        for m, outcome in doc["menus"].items():
            a,b = m.split("/")
            group = "cross" if a[0]!=b[0] else "within"
            states[group][outcome]+=1
            for n,p in [("teacher",forecast),("never",False),("chronological",chrono),("file_only",group=="cross")]:
                menuclass.setdefault(group,{}).setdefault(n,[]).append((p,outcome=="mixed_only"))
    return dict(classification={k:classification(v) for k,v in preds.items()},coverage=dict(coverage),
                spearman_score_net_count=rankcorr(score,observed),
                menu_states={k:{s:v[s] for s in ["both","pure_only","mixed_only","neither"]} for k,v in states.items()},
                menu_classification={g:{k:classification(p) for k,p in classes.items()} for g,classes in menuclass.items()})


def replay(include_time=True):
    pred,boxes,dense = read("prediction")["documents"],read("decisions")["models"],read("dense")
    assert len(pred)==2 and len(boxes)==2
    out,allrows = {},[]
    for family, docs in pred.items():
        block = []
        rank = sorted(docs,key=lambda d:(-docs[d]["score"],d))
        for d, info in docs.items():
            widths = info["proxy_width"]
            assert info["score"] == math.fsum(widths["pure"][k]-widths["mixed"][k] for k in widths["pure"])/4
            assert info["predicted_strict"] == (d in rank[:3])
            ref = boxes[family]["documents"][d]
            row = dict(id=d,pred=info["predicted_strict"],score=info["score"],chrono=int(d[-2:])<=3,
                       pure=0,mixed=0,menus={})
            for key in boxes[family]["menus"]:
                a,b = [bool(ref[k]["eligible"][key]) for k in ("pure","mixed")]
                row["pure"]+=a
                row["mixed"]+=b
                row["menus"][key] = ("both" if b else "pure_only") if a else ("mixed_only" if b else "neither")
                for k in ("pure","mixed"):
                    for action in ref[k]["eligible"][key]:
                        assert action in dense["models"][family][d]["eligible"][key]
            block.append(row)
        assert len(block)==12 and sum(r["pred"] for r in block)==3
        out[family] = summarize(block) | {"documents":block}
        allrows.extend(block)
    overall = summarize(allrows)
    coverage,c = overall["coverage"],overall["classification"]
    gates = dict(outscore_never=c["teacher"]["accuracy"]>c["never"]["accuracy"],
                 outrelease_controls=coverage["teacher"]>max(coverage["always_pure"],coverage["chronological"]),
                 positive_each=all(f["classification"]["teacher"]["TP"]>0 for f in out.values()),
                 no_wrong_or_unenclosed=not dense["errors"])
    result = dict(families=out,pooled=overall,success_criteria=gates)
    if include_time:
        rt = read("timings")
        result["cost"] = {}
        for fam,docs in rt["models"].items():
            family_time, fallback, increment, perdoc = Counter(),Counter(),Counter(),{}
            for d,runs in docs.items():
                assert len(runs)==3
                med,extra,count = {},{},{}
                for kind in ("direct","pure","mixed"):
                    rows, extras, calls = [],[],[]
                    for j,run in enumerate(runs):
                        order = ["direct","pure","mixed"]
                        shift = (int(d[-2:])-1+j)%3
                        assert run["order"]==order[shift:]+order[:shift]
                        common = sum(s["wall_s"] for s in run["common"].values())
                        own = sum(s["wall_s"] for s in run["stages"][kind].values())
                        candidate = sum(v["wall_s"] for n,v in run["common"].items() if n!="partitions")
                        rows.append(common+own)
                        extras.append(common+own-candidate)
                        if kind=="direct":
                            calls.append(1)
                        else:
                            unresolved = sorted(k for k,v in boxes[fam]["documents"][d][kind]["eligible"].items() if not v)
                            assert sorted(run["unresolved"][kind])==unresolved
                            yes = int("fallback_teacher" in run["stages"][kind])
                            assert yes==int(bool(unresolved))
                            calls.append(yes)
                    assert len(set(calls))==1
                    med[kind],extra[kind],count[kind]=median(rows),median(extras),calls[0]
                for name,k in [("direct","direct"),("pure","pure"),("mixed","mixed"),
                               ("teacher","mixed" if pred[fam][d]["predicted_strict"] else "pure"),
                               ("chronological","mixed" if int(d[-2:])<=3 else "pure")]:
                    family_time[name]+=med[k]
                    increment[name]+=extra[k]
                    fallback[name]+=count[k]
                perdoc[d] = dict(median_s=med,calls=count)
            result["cost"][fam] = dict(seconds=dict(family_time),incremental_seconds=dict(increment),
                                       teacher_calls=dict(fallback),documents=perdoc,
                                       direct_faster=family_time["direct"]<family_time["mixed"],
                                       pure_faster=family_time["pure"]<family_time["teacher"])
        if (HERE/"screen-cost.json").exists():
            survey = read("screen-cost")
            result["screen_setup_s"] = {k:survey[k] for k in ("torch_setup_s","compiler_setup_s")}
            for fam, docs in survey["documents"].items():
                pure = sum(s["encode_s"]["pure"] for s in docs.values())
                mixed = sum(s["encode_s"]["mixed"] for s in docs.values())
                probe = sum(s["proxy_build_partition_s"]+sum(s["proxy_read_certify_s"].values()) for s in docs.values())
                times = result["cost"][fam]["seconds"]
                savings = times["pure"] - times["teacher"]
                result["cost"][fam]["upfront_s"] = dict(pure_encode=pure,mixed_encode=mixed,
                    proxy_build_and_certify=probe,screened_both_writes_and_proxy=pure+mixed+probe,
                    warm_reuses_to_beat_always_pure=(math.floor((mixed+probe)/savings)+1 if savings>0 else None))
                producer = read("teacher-capture")[fam]["teacher"]["native"]["total_s"]
                result["cost"][fam]["upfront_s"]["shared_teacher_capture"] = producer
                result["cost"][fam]["warm_reuses_to_beat_direct"] = {
                    policy:(math.floor((producer+cost)/(times["direct"]-times[policy]))+1
                            if times["direct"]>times[policy] else None)
                    for policy,cost in [("pure",pure),("mixed",mixed),("teacher",pure+mixed+probe)]}
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--without-time",action="store_true")
    p.add_argument("--write",type=Path)
    args=p.parse_args()
    obj=replay(not args.without_time)
    if args.write:
        data=(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
        if args.write.exists():
            assert args.write.read_bytes()==data
        else:
            args.write.write_bytes(data)
    print(json.dumps({k:v for k,v in obj.items() if k in ("pooled","success_criteria")},indent=2))

