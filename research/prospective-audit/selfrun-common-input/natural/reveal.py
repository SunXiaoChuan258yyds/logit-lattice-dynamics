"""Reveal the two preregistered book panels after all four predictions are locked."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0,str(STUDY))
import dense_audit as d

REGISTRATION = "4e6784168d98e47911efd0a04fcf210fb7ee8355"
PANELS = ("panel1","panel2")
FIXED = {"smol135":"late","qwen05":"middle"}
BOOKS = [11,1342,84,2701,1661,98,76,120,35,174,219,1260]
METHODS = ("midpoint","matched_qeval","paired","separate","anchored_midpoint","source_winner")
DOCS = [f"doc{i:02d}" for i in range(1,13)]


def require(ok,message):
    if not ok:
        raise ValueError(message)


def frozen_inputs(work,commit):
    """Validate all four forecast locks and all shared input identities before dense I/O."""
    subprocess.run(["git","-C",str(d.REPO),"merge-base","--is-ancestor",REGISTRATION,commit],check=True)
    books = d.committed(REGISTRATION,HERE/"sources.json")["books"]
    require([b["book_id"] for b in books]==BOOKS,"Book order differs")
    packet_dir = HERE/"records"
    ready = []
    for pi,panel in enumerate(PANELS,1):
        texts_path = HERE/panel/"documents.json"
        texts = d.committed(REGISTRATION,texts_path)
        require(len(texts)==len(books),"Incomplete book panel")
        for book,doc,label in zip(books,texts,DOCS):
            chosen = [p for p in book["selected"] if p["panel"]==pi]
            require(book["status"]=="ok" and len(chosen)==1 and chosen[0]["id"]==doc["id"]==label and
                    chosen[0]["text_sha256"]==hashlib.sha256(doc["text"].encode()).hexdigest(),"Registered paragraph differs")
        for fam in d.FAMILIES:
            source = work/panel/fam
            bank = packet_dir/panel
            files = {key:bank/f"{fam}-{key}.json" for key in ("rows","packets","forecast")}
            rows,pack,pred = (d.committed(commit,files[key]) for key in ("rows","packets","forecast"))
            require(source.joinpath("forecast.json").read_bytes()==files["forecast"].read_bytes() and
                    source.joinpath("rows.json").read_bytes()==files["rows"].read_bytes() and
                    source.joinpath("packets/packets.json").read_bytes()==files["packets"].read_bytes(),"Working and locked files differ")
            rh = d.sha(files["rows"])
            require(pack["family"]==rows["family"]==pred["family"]==fam and
                    pred["rows_sha256"]==pack["rows_sha256"]==rh and pred["packets_sha256"]==d.sha(files["packets"]) and
                    pred["reader_sha256"]==d.sha(STUDY/"readers.py") and pred["gamma"]==d.GAMMA and
                    set(pred["names"])==set(d.NAMES) and set(pred["scopes"])=={"all",*DOCS} and set(pack["docs"])==set(DOCS),
                    "Prediction, rows or packet identity differs")
            require(rows["documents_sha256"]==d.sha(texts_path) and len(rows["rows"])==24 and
                    len(rows["documents"])==len(texts),"Unregistered text or row count")
            for i,(entry,doc) in enumerate(zip(rows["documents"],texts)):
                ids = entry["token_ids"]
                pos = [len(ids)-4,len(ids)-2]
                require(entry["id"]==doc["id"] and entry["text_sha256"]==hashlib.sha256(doc["text"].encode()).hexdigest()
                        and pos==entry["positions0"] and rows["rows"][2*i:2*i+2]==
                        [{"row":2*i+j,"doc":doc["id"],"position0":k,"target_id":ids[k+1]} for j,k in enumerate(pos)],
                        "Token or label identity differs")
            for b in ("4","8"):
                tier = pred["scopes"]["all"]["tiers"][b]
                require(tier["native_bytes"]==sum(x["native"][b]["bytes"] for x in pack["docs"].values()) and
                        tier["topk_bytes"]==sum(x["topk"][b]["bytes"] for x in pack["docs"].values()),
                        "Forecast uses different payments")
            originals = STUDY/"records"/fam
            old = d.committed(REGISTRATION,originals/"candidates-capture.json")["candidates"]
            old["teacher"] = d.committed(REGISTRATION,originals/"teacher-capture.json")
            for name,ref in old.items():
                cap = d.read(source/f"{name}-capture.json")
                same = ("family","alias","model_sha256","llama_dll_sha256","threads","backend","native_binding_sha256")
                require(all(cap[x]==ref[x] for x in same) and cap["registration"]==REGISTRATION and
                        cap["rows_sha256"]==rh and cap["documents_sha256"]==d.sha(texts_path) and
                        cap["sha256"]==(pack["teacher_sha256"] if name=="teacher" else pred["candidate_sha256"][name]),
                        "Weight, runtime or capture identity differs")
            ready.append((panel,fam,pred,pack,{k:d.sha(path) for k,path in files.items()}))
    return ready


def fixed_action(name,scope,details,ix,draws):
    winner = scope["winner"]
    regret = scope["kl"][name]-scope["kl"][winner]
    bounds = [[0.,0.]]
    for other in d.NAMES:
        if other==name:
            continue
        a,b = sorted((name,other))
        lo,hi = scope["dense_pair_enclosures"][f"{a}/{b}"]
        bounds.append([lo,hi] if a==name else [-hi,-lo])
    enclosure = [max(x[j] for x in bounds) for j in (0,1)]
    state = "indeterminate" if abs(regret-d.GAMMA)<=1e-8 or enclosure[0]<=d.GAMMA<enclosure[1] else (
            "error" if regret>d.GAMMA else "adequate")
    out = dict(pick=name,regret=regret,status=state,nll=scope["nll"][name],dense_regret_enclosure=enclosure)
    if len(ix)==24:
        delta = np.asarray([details[i]["scores"][name]["kl"]-details[i]["scores"][winner]["kl"]
                            for i in ix]).reshape(12,2).mean(axis=1)
        out["fixed_choices_gap_boot95"] = np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist()
    return out


def summarize_panel(pred,audit,details,fam,draws):
    results = {}
    for doc,scope in audit["scopes"].items():
        source = fixed_action(FIXED[fam],scope,details,pred["scopes"][doc]["rows"],draws)
        nll_winner = min(d.NAMES,key=scope["nll"].get)
        widths = {}
        for b,tier in scope["tiers"].items():
            acts = tier["menus"]["all"]
            widths[b] = {}
            for method in METHODS:
                raw = source if method=="source_winner" else acts[method]
                spend = (0 if method=="source_winner" else tier["topk_bytes"] if method=="matched_qeval" else tier["native_bytes"])
                if raw is None:
                    widths[b][method] = dict(pick=None,status="abstain",teacher_bytes=spend)
                else:
                    n = raw["pick"]
                    widths[b][method] = dict(raw,teacher_bytes=spend,kl=scope["kl"][n],exact_kl_winner=(n==scope["winner"]),
                                         nll_excess=scope["nll"][n]-scope["nll"][nll_winner],nll_minimizer=(n==nll_winner))
        results[doc] = dict(winner=scope["winner"],nll_winner=nll_winner,kl=scope["kl"],nll=scope["nll"],tiers=widths)
    return results


def counts(cells):
    out = {}
    for b in ("4","8"):
        out[b] = {}
        for method in METHODS:
            records = [x["tiers"][b][method] for x in cells]
            totals = {s:sum(a["status"]==s for a in records) for s in ("adequate","error","indeterminate","abstain")}
            answered = len(records)-totals["abstain"]
            spent = sum(a["teacher_bytes"] for a in records)
            out[b][method] = dict(totals,assigned=len(records),answered=answered,coverage=answered/len(records),
                                  bytes_across_decisions=spent,
                                  exact_winners=sum(a.get("exact_kl_winner",False) for a in records),
                                  nll_minimizers=sum(a.get("nll_minimizer",False) for a in records))
    return out


def save(path, data):
    raw = (json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if path.exists():
        require(path.read_bytes()==raw,f"Previous result differs: {path}")
    else:
        with path.open("xb") as f:
            f.write(raw)


def run(work,commit):
    ready = frozen_inputs(work,commit)
    draws = np.random.default_rng(492711).integers(0,12,size=(10000,12))
    out = {"prediction_commit":commit,"registration":REGISTRATION,"book_ids":BOOKS,"bootstrap_seed":492711,
           "bootstrap_draws_i64le_sha256":hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest(),"panels":{}}
    full = {"prediction_commit":commit,"panels":{},"document_threeway":{}}
    primary,documents = [],[]
    flags = []
    all_certificates = defaultdict(int)
    for panel,fam,pred,pack,bindings in ready:
        lock = {"families":{fam:{"teacher_sha256":pack["teacher_sha256"]}}}
        details = d.truth(fam,work/panel,pred,lock)
        audit = d.summarize(pred,details,draws)
        flags.extend([panel,fam,*x] for x in audit["numerical_flags"])
        for scope in audit["scopes"].values():
            for tier in scope["tiers"].values():
                for acts in tier["menus"].values():
                    for method in d.GUARANTEES:
                        action = acts[method]
                        all_certificates["abstain" if action is None else action["status"]] += 1
        full["panels"].setdefault(panel,{})[fam] = dict(audit,rows=details)
        cells = summarize_panel(pred,audit,details,fam,draws)
        full["document_threeway"].setdefault(panel,{})[fam] = cells
        primary.append(cells["all"])
        documents.extend(cells[n] for n in DOCS)
        out["panels"].setdefault(panel,{})[fam] = dict(bindings=bindings,primary=cells["all"],
                                                     first_certified_width=audit["first_certified_width"],
                                                     document_counts=counts([cells[n] for n in DOCS]))
    out["primary"] = counts(primary)
    out["documents"] = counts(documents)
    out["numerical_flags"] = flags
    out["certifications_all_scopes_menus_tiers_methods"] = dict(all_certificates)
    at8 = out["primary"]["8"]
    out["tests"] = dict(midpoint_adequate_all_four=at8["midpoint"]["adequate"]==4,
                        paired_release_at_least_two=at8["paired"]["answered"]>=2,
                        zero_materially_wrong_all_issued=all_certificates["error"]==all_certificates["indeterminate"]==0 and not flags,
                        fixed_source_adequate_at_least_three=at8["source_winner"]["adequate"]>=3,
                        midpoint_corrects_source_8=sum(z["tiers"]["8"]["source_winner"]["status"]=="error" and
                                                       z["tiers"]["8"]["midpoint"]["status"]=="adequate" for z in primary),
                        qeval_corrects_source_8=sum(z["tiers"]["8"]["source_winner"]["status"]=="error" and
                                                    z["tiers"]["8"]["matched_qeval"]["status"]=="adequate" for z in primary))
    save(work/"dense-audit.json",full)
    save(work/"summary.json",out)
    save(HERE/"records/summary.json",out)
    print(json.dumps(out["tests"],sort_keys=True),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prediction-commit",required=True)
    p.add_argument("--work",type=Path,default=d.REPO.parent/"selfrun-common-input/natural")
    a = p.parse_args()
    require(__debug__,"Run without -O")
    run(a.work,a.prediction_commit)

