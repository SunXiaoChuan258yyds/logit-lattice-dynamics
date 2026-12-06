"""Score the phase-read protocol and independently verify the recorded outcomes."""

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
MODELS=("distilgpt2","opt-125m","pythia-1b")
BUDGETS=(.01,.002,.03)
GUARD=1e-10


def digest(path):
    with path.open("rb") as file:
        h=hashlib.sha256()
        for chunk in iter(lambda:file.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def read_records(folder,model):
    keys={}
    with gzip.open(folder/f"{model}.csv.gz","rt",encoding="utf8",newline="") as file:
        for r in csv.DictReader(file):
            key=(r["article"],int(r["position"]),int(r["rep"]),r["writer"],r["method"],float(r["budget"]))
            if key in keys or r["model"]!=model:
                raise ValueError("Duplicate key or unexpected model in phase audit.")
            keys[key]=r
    if len(keys)!=3456:
        raise ValueError(f"Expected 3,456 original records for {model}.")
    return keys


def verify_model(cache,folder,model):
    from cell_readback import CellProblem, SharedPhase
    from phase_read import Reader, generator, layout, pack
    rows=read_records(folder,model)
    changes=[]
    differences={name:0. for name in ("lower","upper","witness","realized_kl","mean_shared")}
    verified=Counter()
    at_two_witnesses={writer:{str(g):0 for g in BUDGETS} for writer in ("shared","independent")}
    binary=cache/f"phase-{model}.bin"
    clean=cache/f"joint-{model}.npz"
    original_file=folder/f"{model}.csv.gz"
    with np.load(clean,allow_pickle=False) as data,binary.open("rb",buffering=0) as stream:
        for row,(z,article,pos) in enumerate(zip(data["scores"],data["article_id"],data["position"],strict=True)):
            p,codes,lo,hi,r=layout(z)
            prob=CellProblem(p,lo,hi)
            phase=SharedPhase(p,lo,hi,r)
            masses=np.pad(p,(0,(-len(p))%64)).reshape(-1,64).sum(axis=1)
            order=np.argsort(-masses,kind="stable")
            checkpoints=sorted({0,1,2,4,8,16,32,64,len(order)//4})
            length=(len(p)+1)//2
            for rep in range(4):
                for writer_number,writer in enumerate(("shared","independent")):
                    offset=(row*8+2*rep+writer_number)*length
                    stream.seek(offset)
                    packed=stream.read(length)
                    fingerprint=hashlib.sha256(packed).hexdigest()
                    pair=np.frombuffer(packed,dtype=np.uint8)
                    bits=np.column_stack((pair&15,pair>>4)).ravel()[:len(p)]>codes
                    gen=generator(model,article,pos,rep,writer)
                    generated=gen.random() if writer=="shared" else gen.random(len(p))
                    if pack(codes+(generated>=1-r).astype(np.uint8))!=packed:
                        raise ValueError("Packed codes disagree with privileged seed replay.")
                    e=np.where(bits,hi,lo)
                    realized=float(np.log1p(p@np.expm1(e))-p@e)
                    key=(str(article),int(pos),rep,writer)
                    def check(method,g,count,status,two,low,upper,witness,byte_count):
                        ref=rows.pop((*key,method,g))
                        if ref["sha256"]!=fingerprint or int(ref["payload"])!=length:
                            raise ValueError("Cache payload differs from original observation.")
                        for name,value in (("lower",low),("upper",upper),("witness",witness),
                                           ("realized_kl",realized),("mean_shared",phase.average)):
                            differences[name]=max(differences[name],abs(float(ref[name])-value))
                        if not low-GUARD<=realized<=upper+GUARD:
                            raise ValueError("Recomputed enclosure misses a realized loss.")
                        if (status=="accept" and realized>g+GUARD) or (status=="reject" and realized<g-GUARD):
                            raise ValueError("Recomputed classification is wrong.")
                        new=dict(status=status,at_two=two,read=count,bytes_read=byte_count)
                        old=dict(status=ref["status"],at_two=ref["at_two"],
                                 read=int(ref["read"]),bytes_read=int(ref["bytes_read"]))
                        if new!=old:
                            changes.append(dict(key=[*key,method,g],original=old,stable=new))
                        verified[method]+=1

                    if writer=="shared":
                        for g in BUDGETS:
                            physical=Reader(stream,offset,codes)
                            n,v,left,right=phase.audit(g,physical.bits)
                            if n!=len(set(physical.groups)) or n!=len(physical.groups):
                                raise ValueError("Duplicate phase block read.")
                            check("phase",g,n,v,v if n<=2 else "unresolved",left,right,right,physical.bytes)

                    physical=Reader(stream,offset,codes)
                    known=np.zeros(len(p),dtype=bool)
                    error=lo.copy()
                    remaining=set(BUDGETS)
                    at_two={g:"unresolved" for g in BUDGETS}
                    previous=0
                    for point in checkpoints:
                        for group in order[previous:point]:
                            idx=int(group)
                            block=slice(64*idx,64*(idx+1))
                            observed=physical.bits(idx)
                            known[block]=True
                            error[block]=np.where(observed,hi[block],lo[block])
                        left,witness,right=prob.complete(known,error)
                        for g in tuple(remaining):
                            v="accept" if right+GUARD<=g else "reject" if left-GUARD>g else "unresolved"
                            if point<=2:
                                at_two[g]=v
                            if point==2 and left+GUARD<=g and witness-GUARD>g:
                                at_two_witnesses[writer][str(g)]+=1
                            if v!="unresolved" or point==checkpoints[-1]:
                                check("cell",g,point,v,at_two[g],left,right,witness,physical.bytes)
                                remaining.remove(g)
                        if not remaining:
                            break
                        previous=point
                    if len(set(physical.groups))!=len(physical.groups):
                        raise ValueError("Duplicate cell block read.")
    if rows:
        raise ValueError("Not all phase-read observations have been verified.")
    return dict(model=model,verified=dict(verified),verified_seed_payloads=768,
                primary_rows_sha256=digest(original_file),packed_payload_sha256=digest(binary),
                clean_cache_sha256=digest(clean),max_numeric_change=differences,
                both_outcomes_witnessed_after_two=at_two_witnesses,
                discrete_changes=changes)


def estimates(article_means,indices):
    vector=np.asarray(article_means,dtype=float)
    lo,hi=np.quantile(vector[indices].mean(axis=1),[.025,.975])
    return dict(mean=float(vector.mean()),low=float(lo),high=float(hi))


def summarize_method(rows,articles,draws,expectation=False):
    counts=Counter()
    metrics={}
    grouped={article:[] for article in articles}
    for row in rows:
        grouped[row["article"]].append(row)
    max_reads=0
    for article in articles:
        records=sorted(grouped[article],key=lambda r:(int(r["position"]),int(r["rep"])))
        if [(int(r["position"]),int(r["rep"])) for r in records]!=[(pos,rep) for pos in (32,64) for rep in range(4)]:
            raise ValueError("Missing position or repetition in article cluster.")
        vals={}
        def add(name,value):
            vals.setdefault(name,[]).append(value)
        for row in records:
            g=float(row["budget"])
            true_score=float(row["realized_kl"])
            truth="accept" if true_score<=g else "reject"
            near=abs(true_score-g)<=GUARD
            mean=float(row["mean_shared"])
            pred="accept" if mean+GUARD<=g else "reject" if mean-GUARD>g else "tie"
            status=pred if expectation else row["status"]
            n=0 if expectation else int(row["read"])
            byte_count=0 if expectation else int(row["bytes_read"])
            groups,payload,metadata=map(int,(row["groups"],row["payload"],row["metadata"]))
            certified=(not expectation) and status in ("accept","reject")
            done_two=(not expectation) and row["at_two"] in ("accept","reject")
            wrong=(status in ("accept","reject")) and truth!=status
            two_outcomes=(not expectation and row["method"]=="cell" and not certified
                          and float(row["lower"])+GUARD<=g and float(row["witness"])-GUARD>g)
            max_reads=max(max_reads,n)
            for key,flag in (("decisions",True),(status,True),("true_accept",truth=="accept"),
                             ("resolved",certified),("within_two",done_two),
                             ("wrong",wrong),("false_accept",wrong and status=="accept"),
                             ("false_reject",wrong and status=="reject"),("guard_realizations",near)):
                counts[key]+=int(flag)
            if not expectation:
                allowed=(int(row["phase_states"])-1).bit_length()
                counts["within_state_binary_bound"]+=int(certified and n<=allowed)
                if row["method"]=="cell":
                    counts["terminal_both_outcomes_witnessed"]+=int(two_outcomes)
                    counts["terminal_unresolved_without_two_witnesses"]+=int(not certified and not two_outcomes)
            counts["blocks_read"]+=n
            counts["payload_bytes_read"]+=byte_count
            counts["metadata_bytes_total"]+=metadata
            counts["full_payload_bytes"]+=payload
            for name,val in (("actual_accept_rate",truth=="accept"),("calls_accept",status=="accept"),
                             ("calls_reject",status=="reject"),("call_error_rate",wrong),
                             ("false_accept_rate",wrong and status=="accept"),
                             ("false_reject_rate",wrong and status=="reject"),
                             ("mean_blocks",n),("block_fraction",n/groups),
                             ("mean_payload_bytes",byte_count),("payload_fraction",byte_count/payload),
                             ("mean_metadata_bytes",metadata),("mean_payload_plus_metadata",metadata+byte_count),
                             ("metadata_charged_fraction",(metadata+byte_count)/(metadata+payload)),
                             ("mean_full_payload",payload)):
                add(name,val)
            if not expectation:
                for name,val in (("resolved",certified),("resolved_two",done_two),("zero_read",n==0),
                                 ("unresolved",not certified),("mean_audit_ms",float(row["time_ms"]))):
                    add(name,val)
                if row["method"]=="cell":
                    add("terminal_both_outcomes_witnessed",two_outcomes)
            else:
                add("accuracy",status==truth)
        for name,array in vals.items():
            metrics.setdefault(name,[]).append(float(np.mean(array)))
    return dict(counts=dict(sorted(counts.items())),max_reads=max_reads,
                estimates={k:estimates(v,draws) for k,v in metrics.items()}),metrics


def score(folder,verification):
    all_rows={model:read_records(folder,model) for model in MODELS}
    articles=sorted({k[0] for k in all_rows[MODELS[0]]})
    if len(articles)!=48:
        raise ValueError("Unexpected article panel.")
    draws=np.random.default_rng(20261301).integers(0,len(articles),(4000,len(articles)))
    out=dict(bootstrap=dict(unit="article",seed=20261301,replicates=4000,interval="pointwise percentile 95%"),
             allowed_groups_uncertainty="fixed checkpoints; articles paired across methods and writers",
             numerical_guard=GUARD,verification=verification,results={})
    for model,all_records in all_rows.items():
        v=verification[model]
        if (v["primary_rows_sha256"]!=digest(folder/f"{model}.csv.gz")
                or set(articles)!={k[0] for k in all_records}):
            raise ValueError("Unverified primary records or mismatched articles.")
        # Publish changes alongside the original rows if a future verifier differs.
        if v["discrete_changes"]:
            raise ValueError("Stable decisions differ. Review the saved old/new comparisons before scoring.")
        budgets={}
        for g in BUDGETS:
            subset=[r for k,r in all_records.items() if k[-1]==g]
            methods={}
            vectors={}
            for name,writer,method,expectation in (("shared_phase","shared","phase",False),
                                                    ("shared_cell","shared","cell",False),
                                                    ("independent_cell","independent","cell",False),
                                                    ("shared_mean_only","shared","phase",True)):
                selected=[r for r in subset if r["writer"]==writer and r["method"]==method]
                methods[name],vectors[name]=summarize_method(selected,articles,draws,expectation)
            contrasts={}
            for left,right,fields in (("shared_phase","shared_cell",("resolved_two","resolved","block_fraction","mean_blocks","mean_payload_bytes")),
                                      ("independent_cell","shared_cell",("resolved_two","resolved","actual_accept_rate","block_fraction")),
                                      ("shared_mean_only","shared_phase",("call_error_rate",))):
                for metric in fields:
                    difference=np.asarray(vectors[left][metric])-vectors[right][metric]
                    contrasts[f"{left}_minus_{right}_{metric}"]=estimates(difference,draws)
            budgets[str(g)]=dict(methods=methods,paired=contrasts)
        out["results"][model]=budgets
    p1,p2,all_binary=[],[],[]
    for model in MODELS:
        primary=out["results"][model]["0.01"]
        m=primary["methods"]["shared_phase"]
        p1.append(m["estimates"]["resolved_two"]["mean"]>=.99)
        p2.append(primary["paired"]["shared_phase_minus_shared_cell_resolved_two"]["mean"]>=.20)
        all_binary.append(m["counts"]["within_state_binary_bound"]==m["counts"]["decisions"])
    out["primary_predictions"]=dict(models=list(MODELS),within_two_at_least_99pct=p1,
                                    within_two_at_least_99pct_all=all(p1),all_by_binary_bound=all_binary,
                                    advantage_at_least_20pp=p2,advantage_in_at_least_two=sum(p2)>=2)
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records",type=Path,default=ROOT/"results/phase-read")
    parser.add_argument("--verify-model",choices=MODELS)
    parser.add_argument("--cache",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--verification-dir",type=Path)
    args=parser.parse_args()
    if args.verify_model:
        if not args.cache or not args.output:
            parser.error("--verify-model requires --cache and --output")
        report=verify_model(args.cache,args.records,args.verify_model)
        args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
        print(args.verify_model,report["verified"],len(report["discrete_changes"]),flush=True)
    else:
        published=args.records/"summary.json"
        if args.verification_dir is None:
            verification=json.loads(published.read_text(encoding="utf8"))["verification"]
        else:
            verification={m:json.loads((args.verification_dir/f"phase-stable-{m}.json").read_text(encoding="utf8"))
                          for m in MODELS}
        result=score(args.records,verification)
        if args.output:
            args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
        elif result!=json.loads(published.read_text(encoding="utf8")):
            raise ValueError("The public scorecard differs from its recomputation.")
        print(json.dumps(result["primary_predictions"],sort_keys=True),flush=True)
