"""Offline public candidate census and conditional I/O accounting for eight held-out rows."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re


HERE=Path(__file__).resolve().parent
SRC=HERE.parent/"sources/eaddario"


def load(path):
    return json.loads(path.read_bytes())


def metric(text, pattern):
    return re.search(pattern,text,flags=re.M).group(1)


def local_candidates(obj, logs, directory, table):
    assert set(logs)=={p for p in directory if p.endswith(".ppx")}
    card=table["tables"][0]["rows"]
    f16,= [q for q in card if q["kld"] is None]
    evidence=[]
    for filename,text in sorted(logs.items()):
        raw=text.encode("utf8")
        digest=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
        assert digest==directory[filename]["oid"] and len(raw)==directory[filename]["size"]
        base=metric(text,r"^Mean PPL\(base\)\s*:\s*([\d.]+)")
        ppl=metric(text,r"^Mean PPL\(Q\)\s*:\s*([\d.]+)")
        kld=metric(text,r"^Mean\s+KLD:\s*([\d.]+)")
        assert base==f16["ppl"]
        m,=[x for x in card if (x["ppl"],x["kld"])==(ppl,kld)]
        loader=re.search(r" tensors from (.+?\.gguf)",text)
        evidence.append(dict(source=f"https://huggingface.co/{obj['repo']}/blob/{obj['revision']}/{filename}",card_line=m["line"],
            card_label=m["label"], candidate=Path(loader.group(1)).name if loader else Path(filename).stem+".gguf",
            candidate_from_loader=bool(loader),native_kld=kld,candidate_ppl=ppl,base_ppl=base))
    assert len({v["candidate"].lower() for v in evidence})==len(evidence)
    assert len({v["card_line"] for v in evidence})==len(evidence)==len(card)-1
    return evidence


def signed_costs(s, reads):
    A,F,E=(s[k] for k in ("raw","full","effective"))
    # Positive savings equal bytes of the comparator less bytes of the alternative.
    keep_F=reads*F
    return dict(reads=reads, per_read_saving=F-E,
        existing_full_read_raw=keep_F-(A+E+reads*E),
        existing_full_read_full=keep_F-(F+E+reads*E),
        existing_raw_read_raw=reads*A-(A+E+reads*E),
        fresh_full=A+(reads+1)*F, fresh_effective=A+(reads+1)*E,
        fresh_saving=(reads+1)*(F-E))


def threshold(s, input_kind):
    A,F,E=(s[k] for k in ("raw","full","effective"))
    return ((A if input_kind=="raw" else F)+E)//(F-E)+1 if F>E else None


def transferred_threshold():
    # Every input to this policy comes from the separate 4B reference and the
    # candidate count. It reads zero rows from the six target libraries.
    obj=load(HERE.parent/"cross-evaluator/encoded.json")
    sample=[g for g in obj["groups"] if g["frame"]=="sample"]
    assert len(sample)==16 and sum(g["rows"] for g in sample)==64
    F=sum(g["native_bytes"] for g in sample)
    E=sum(g["effective_bytes"] for g in sample)
    assert (F,E)==(2616901,1538504)
    return (F+E)//(F-E)+1


def census():
    evidence=gzip.decompress((HERE/"demand-evidence.json.gz").read_bytes())
    data=json.loads(evidence);heads=load(HERE/"headers.json")
    tables=load(SRC/"tables.json");directories=load(SRC/"other-files.json")
    holdout={r["repo"]:r for r in load(HERE/"holdout.json")["panels"]}
    pilots={r["repo"]:r for r in load(HERE/"forecast.json")}
    prior=transferred_threshold()
    results=[]
    for h in heads:
        obj=h["obj"];repo=obj["repo"]
        if repo in data["eaddario"]:
            files=local_candidates(obj,data["eaddario"][repo],directories[repo],tables[repo])
            counts=[len(files)]
        elif repo.startswith("ttindall/"):
            files={}
            for run in data["halocline_runs"]:
                text="\n".join(run["evidence_lines"])
                assert obj["sha256"] in text
                for name,kld,ppl in re.findall(r"^quality-(\S+): KLD mean ([\d.]+).*?base PPL ([\d.]+)",text,re.M):
                    assert "exit 0 quality "+name in text and ppl=="7.5257"
                    entry=files.setdefault(name,dict(kld=kld,base_ppl=ppl,runs=[]))
                    assert entry["kld"]==kld
                    entry["runs"].append(run["url"])
            assert {k:len(v["runs"]) for k,v in files.items()}=={"Q6":2,"IQ4":1}
            counts=[len(files)]
        else:
            assert repo=="devvexus/ms-kld-reference"
            public=data["mad_shift"];files=public["separate_web"]+public["aggregate_only"]
            assert len({w["candidate"] for w in files})==len(files)
            assert ("-c "+str(h["context"])) in public["command"] and ("--chunks "+str(h["chunks"])) in public["command"]
            assert Path(obj["file"]).name in public["command"] and public["base_ppl"]=="8.7545"
            counts=[len(public["separate_web"]),len(files)]
        p=holdout[repo];s=p["stats"]
        assert p["object_sha"]==obj["sha256"] and all(s[k]==p["directory"]+sum(g["bytes"][k] for g in p["groups"]) for k in ("raw","effective","full"))
        result=dict(repo=repo, dimensions=[h["chunks"],h["context"],h["vocabulary"]],counts=counts,candidates=files,
                  separate=[signed_costs(s,k) for k in counts],shared=signed_costs(s,1),
                  pilot_sensitivity=[signed_costs(pilots[repo]["predicted"],k) for k in counts],
                  published_answer_additional_archive_reads=0)
        pilot=pilots[repo]["predicted"]
        result["thresholds"]={source:dict(pilot=threshold(pilot,source),observed=threshold(s,source)) for source in ("raw","full")}
        result["conditional_policies"]=[]
        for k in counts:
            actual=signed_costs(s,k)["existing_full_read_full"]>0
            rules={"target_pilot":k>=threshold(pilot,"full"),"qwen4b_transfer":k>=prior,"always_convert":True,"always_keep":False}
            result["conditional_policies"].append(dict(k=k,actual_convert=actual,convert=rules,correct={n:a==actual for n,a in rules.items()}))
        results.append(result)
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--json",action="store_true");args=p.parse_args()
    rows=census()
    if args.json:print(json.dumps(rows,indent=2,ensure_ascii=False))
    else:
        print("archive K raw-input conversion full-input conversion fresh full fresh effective fresh saving all-shared full-input conversion")
        for r in rows:
            for a in r["separate"]:
                print(r["repo"],a["reads"],a["existing_full_read_raw"],a["existing_full_read_full"],a["fresh_full"],a["fresh_effective"],a["fresh_saving"],r["shared"]["existing_full_read_full"])
        print("full-input action accuracy at published counts (correct / panels)")
        for scope,items in (("four original families",rows[:4]),("two outside operators",rows[4:]),("all panels",rows)):
            metrics={name:sum(r["conditional_policies"][0]["correct"][name] for r in items) for name in items[0]["conditional_policies"][0]["correct"]}
            assert all(all(v["correct"]==r["conditional_policies"][0]["correct"] for v in r["conditional_policies"]) for r in items)
            print(scope,len(items),metrics)
