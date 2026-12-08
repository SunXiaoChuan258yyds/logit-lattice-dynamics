"""Compare all physically guaranteed publisher actions on first-answer rows."""
from itertools import combinations
from inputs import HERE, WORK, FAMILIES, PUBS, read, save,sha


def eligible(bounds):
    upper=dict.fromkeys(PUBS,0.)
    for a,c in combinations(PUBS,2):
        lo,hi=bounds[a+"/"+c]
        upper[a]=max(upper[a],hi)
        upper[c]=max(upper[c],-lo)
    return {n for n in PUBS if upper[n]<=1e-4}


def main():
    src=read(HERE/"rows-results.json")
    forecasts=read(HERE/"forecasts.json")["families"]
    out={}
    for f in FAMILIES:
        file=HERE.parent/"census/mixed-record/qa"/(f+"-forecast.json")
        mixed=read(file)
        assert forecasts[f]["row_forecasts_sha256"]==sha(WORK/f/"row-forecasts.json")
        pure=read(WORK/f/"row-forecasts.json")["8"]
        assert mixed["rows_sha256"]==forecasts[f]["rows_sha256"] and mixed["candidates"]==forecasts[f]["candidate_sha256"]
        per={}
        for d in pure:
            qid=d["id"]
            z=mixed["documents"][qid]
            m=z["decisions"]["all"]
            risk={r["model"]:r["kl"] for r in src if r["family"]==f and r["id"]==qid and r["model"] in PUBS}
            sets=dict(native=eligible(d["native"]),sparse=eligible(d["sparse"]["avx2"]),mixed=set(m["eligible"]["avx2"]))
            sets["extra"]=sets["mixed"]-(sets["native"]|sets["sparse"])
            for a,b in combinations(PUBS,2):
                for mode in ("offset","avx2"):
                    lo,hi=z["bounds"][mode][a+"/"+b]
                    assert lo<=risk[a]-risk[b]<=hi
            assert all(risk[n]-min(risk.values())<=1e-4 for v in sets.values() for n in v)
            per[qid]={m:sorted(v) for m,v in sets.items()}
        out[f]=dict(conditional_eligible_actions={k:sum(len(v[k]) for v in per.values()) for k in next(iter(per.values()))},
                    conditional_nonempty_titles={k:sum(bool(v[k]) for v in per.values()) for k in next(iter(per.values()))},
                    per_title=per,mixed_sha256=sha(file))
    save(HERE/"within-title.json",out)
    for f,d in out.items():
        print(f,d["conditional_eligible_actions"],d["conditional_nonempty_titles"])


if __name__=="__main__":
    main()
