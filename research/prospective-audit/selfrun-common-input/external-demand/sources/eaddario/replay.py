"""Replay policy scores and method comparisons from the pinned public tables."""
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
D=Decimal


def read(name):
    return json.loads((HERE/name).read_bytes())


def amounts(ours,other):
    result={}
    for field in ("ppl","kld","rho"):
        a,b=ours.get(field),other.get(field)
        if a is None or b is None:
            result[field]=None
            continue
        sign=D(a).compare(D(b)) * (1 if field=="rho" else -1)
        result[field]={1:"optimized",0:"tie",-1:"comparator"}[int(sign)]
    return result


def dominance(record,metric):
    k,r=record["winner"]["kld"],record["winner"][metric]
    if k is None or r is None:
        return "unreported"
    if k==r:
        return "both "+k if k!="tie" else "both tied"
    if k=="tie":
        return r+" weakly dominates, KL tied"
    if r=="tie":
        return k+" weakly dominates, "+metric+" tied"
    return "incomparable"


def summarize(rows):
    info=dict(pairs=len(rows),cards=len({r["repo"] for r in rows}))
    for metric in ("kld","rho","ppl"):
        info["optimized_"+metric]=dict(Counter(r["winner"][metric] for r in rows))
        use=[r for r in rows if r.get("larger") in ("optimized","comparator") and r["winner"][metric] is not None]
        info["larger_"+metric]=dict(predictions=len(use),strict_hits=sum(r["larger"]==r["winner"][metric] for r in use),
                                    metric_ties=sum(r["winner"][metric]=="tie" for r in use))
    info["size_comparison"]=dict(Counter(r["larger"] for r in rows))
    info["KL_and_rho"]=dict(Counter(dominance(r,"rho") for r in rows))
    info["KL_and_PPL"]=dict(Counter(dominance(r,"ppl") for r in rows))
    return info


def take(row,receipt=None):
    out={k:row.get(k) for k in ("line","label","ppl","rho","kld","bpw","size_reported")}
    if receipt is not None:
        out["file"]=receipt
    return out


def cards_primary(ledger,identity,chrono,first_identity):
    out=[]
    for repo,e in ledger.items():
        if not e["primary"]:
            continue
        hist=identity[repo]
        source={r["line"]:r for t in e["tables"] for r in t["rows"]}
        for p in e["primary"]:
            sides=[]
            for k in ("optimized","comparator"):
                line=p[k+"_line"]
                f=first_identity[repo]["files"][str(line)]
                last=hist["files"][str(line)]
                # This census has identical digest and byte recoverability at both dates.
                assert (f.get("sha256"),f["bytes"])==(last.get("sha256"),last["bytes"])
                sides.append(take(source[line],f))
            a,b=sides
            x,y=a["file"]["bytes"],b["file"]["bytes"]
            larger=("unresolved" if x is None or y is None else "optimized" if x>y else "comparator" if x<y else "tie")
            first=chrono[repo]["first_complete"]
            out.append(dict(repo=repo,stratum=p["stratum"],comparator_type=p["comparator_type"],
                first_complete=first["date"][:10],last_card_edit=hist["card_version"]["date"][:10],
                optimized=a,comparator=b,winner=amounts(a,b),larger=larger))
    return out


def group(rows,field):
    vals=sorted(set(r[field] for r in rows))
    return {v:summarize([r for r in rows if r[field]==v]) for v in vals}


def periods(rows,field):
    dates=sorted({r[field] for r in rows})
    cut=dates[(len(dates)-1)//2]
    return dict(unique_dates=dates,early_inclusive=cut,earlier=summarize([r for r in rows if r[field]<=cut]),
                later=summarize([r for r in rows if r[field]>cut]),
                annual={y:summarize([r for r in rows if r[field][:4]==y]) for y in sorted({r[field][:4] for r in rows})},
                monthly={m:summarize([r for r in rows if r[field][:7]==m]) for m in sorted({r[field][:7] for r in rows})})


def method_rows(ledger):
    result=[]
    def pair(repo,name,a,b,provenance):
        result.append(dict(repo=repo,comparison=name,optimized=a,comparator=b,winner=amounts(a,b),provenance=provenance))
    for repo,e in ledger.items():
        t=e["tables"]
        short=repo.split("/")[1]
        if short in ("Inkling-2-Mini-DKL","Inkling-2-Mini-JQK"):
            controls=[(1,2,"standard llama.cpp","")] if short.endswith("-DKL") else [
                (1,2,"ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF","GSQ-RCO-"),(3,4,"unsloth/Inkling-2-Mini-GGUF","UD-")]
            for b,a,title,prefix in controls:
                optimized=t[a]["rows"]
                comparator=t[b]["rows"]
                assert len(optimized)==len(comparator)
                for r,q in zip(optimized,comparator):
                    assert q["label"].replace(prefix,"")==r["label"]
                    pair(repo,title,take(r),take(q),"explicit size-matched Delta-KL variants outside repository")
        elif short=="Nanbeige4.3-33B-JQK":
            rows={r["label"].removeprefix("Nanbeige4.3-33B-"):r for r in t[0]["rows"]}
            for typ in ("Q2_K","Q3_K","Q4_K","Q5_K","Q6_K","Q8_0"):
                a,b=rows["J"+typ],rows[typ]
                pair(repo,"JQ versus Q same nominal number",take(a,a["artifact"]),take(b,b["artifact"]),
                     "both linked in card; no exact-size claim")
        elif short in ("JQ2_K-JQ6_K-Test-Models","IQ2_NL-IQ3_NL-Test-Models"):
            for z in t:
                if z["columns"][0]!="S·Type":
                    continue
                for r in z["rows"]:
                    vals=r["aligned_cells"]
                    def side(tag):
                        f={k:vals[tag+"·"+c].replace("**","").strip() for c,k in
                           [("Type","label"),("BPW","bpw"),("GiB","size_GiB_reported"),("PPL","ppl"),("KLD","kld")]}
                        f["line"]=r["line"]
                        return f
                    a,b=side("F"),side("S")
                    pair(repo,z["headings"][-1].lstrip("# "),a,b,
                         "author reports bit-identical fork and standard" if short.startswith("IQ2_NL") and
                         a["label"] in ("Q4_K","Q5_K","Q6_K","Q8_0") else "author-aligned fork and standard method-table row")
    return result


def results():
    ledger,ids,chrono=read("tables.json"),read("historical-identities.json"),read("chronology.json")
    inventory=read("inventory.json")
    assert set(ledger)==set(inventory)==set(ids)
    primary=cards_primary(ledger,ids,chrono,read("first-identities.json"))
    logs=read("native-scores.json")
    separated=Counter()
    for r in primary:
        a,b=[logs[r["repo"]][str(r[name]["line"])] for name in ("optimized","comparator")]
        for side,f in zip(("optimized","comparator"),(a,b)):
            assert all(f["exactly_matches_card"].values())
            assert all(D(r[side][k])==D(f[n]) for k,n in [("ppl","ppl"),("kld","kld"),("rho","rho_pct")])
        assert (a["base_ppl"],a["base_ppl_se"])==(b["base_ppl"],b["base_ppl_se"])
        for k in ("kld","ppl"):
            separated[k]+=abs(D(a[k])-D(b[k]))>D("1.96")*(D(a[k+"_se"])+D(b[k+"_se"]))
    assert len({(r["repo"],r["optimized"]["line"],r["comparator"]["line"]) for r in primary})==len(primary)
    second=method_rows(ledger)
    review={}
    for r in second:
        g=review.setdefault(r["repo"],{})
        g.setdefault(r["comparison"],[]).append(r)
    secondary={}
    for k,v in review.items():
        secondary[k]={name:dict(rows=len(rs),lower_KL=dict(Counter(r["winner"]["kld"] for r in rs)),
                                 lower_PPL=dict(Counter(r["winner"]["ppl"] for r in rs)),
                                 KL_and_PPL=dict(Counter(dominance(r,"ppl") for r in rs)),
                                 KL_and_rho=dict(Counter(dominance(r,"rho") for r in rs)),
                                 equal_reported_bpw=sum(r["optimized"].get("bpw") is not None and
                                                     r["optimized"]["bpw"]==r["comparator"].get("bpw") for r in rs)) for name,rs in v.items()}
    return dict(census=dict(cards=len(ledger),files=sum(len(m["files"]) for m in inventory.values()),
        classes=dict(Counter(x["classification"] for x in ledger.values()))),
        retention_by_card={k:v["retention"] for k,v in ledger.items()},primary_pairs=primary,
        primary_summary=summarize(primary),strata=group(primary,"stratum"),comparator=group(primary,"comparator_type"),
        native_check=dict(unique_rows=sum(map(len,logs.values())),matching_scalars=3*sum(map(len,logs.values())),
                          primary_pairs_with_same_reported_teacher_PPL=len(primary),
                          descriptive_nonoverlap_of_two_marginal_95pct_SE_bands=dict(separated)),
        first_complete_periods=periods(primary,"first_complete"),last_card_edit_periods=periods(primary,"last_card_edit"),
        other_method_pairs=second,other_method_summary=secondary)


if __name__=="__main__":
    out=(json.dumps(results(),sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()
    path=HERE/"results.json"
    if path.exists():
        assert path.read_bytes()==out,"Public evidence failed deterministic replay"
    else:
        path.write_bytes(out)
    print("Verified "+str(len(out))+" result bytes")
