"""Portable exact lotteries on all registered three-file menus and the eight compatible teachers."""
import argparse
from collections import defaultdict
from fractions import Fraction as F
import hashlib
import itertools
import json
from pathlib import Path
import sys
from game import certified_game

HERE=Path(__file__).resolve().parent
MIX=HERE.parent
SC=MIX.parent/"qeval-certificate"
STUDY=MIX.parents[1]
G=F(1,10000)
QALOCK="1eb95aef504300402142de7ff2e220501d665296"
PROTOCOL="eb08f820b7ccd27112886b95462ef7a4712a764cfd7bb0ec70c6e8b0da6143ec"
PUBLISHERS=("bartowski","mradermacher","quantfactory")
NATURAL=("early","late","middle")
used={}


def read(path):
    raw=path.read_bytes()
    used[path.relative_to(STUDY).as_posix()]=hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def average(x):
    return sum(map(F,x))/len(x)


def matrix(names,bounds):
    def u(a,b):
        if a==b:return F(0)
        if a+"/"+b in bounds:return F(bounds[a+"/"+b][1])
        return -F(bounds[b+"/"+a][0])
    return [[u(a,b) for b in names] for a in names]


def dense_cost(rows,names):
    vals={a:average([x[a][0] for x in rows]) for a in names}
    lo={a:average([x[a][1] for x in rows]) for a in names}
    hi={a:average([x[a][2] for x in rows]) for a in names}
    assert all(lo[a]<=vals[a]<=hi[a] for a in names)
    return vals,{a+"/"+b:(lo[a]-hi[b],hi[a]-lo[b]) for a,b in itertools.combinations(names,2)}


def scopes():
    dense_path=STUDY/"records/dense-rows.jsonl"
    raw=dense_path.read_bytes()
    used["records/dense-rows.jsonl"]=hashlib.sha256(raw).hexdigest()
    census=defaultdict(dict)
    for row in map(json.loads,raw.splitlines()):
        if "candidate" in row:census[row["family"]][row["candidate"]]=row["rows"]
    nt=read(STUDY/"natural/records/position-risks.json")["units"]
    for panel in ("census","panel1","panel2"):
        for fam in ("smol135","qwen05"):
            is_c=panel=="census"
            pred=read(STUDY/"census/records"/(fam+"-forecast.json") if is_c else
                      STUDY/"natural/records"/panel/(fam+"-forecast.json"))
            sp=read(SC/"upper-bounds"/(panel+"-"+fam+".json"))
            mix=read(MIX/"records"/(panel+"-"+fam+".json"))
            assert mix["candidates"]==pred["candidate_sha256"]
            for scope,tiers in sp["bounds"].items():
                group="designed" if is_c else ("natural-panels" if scope=="all" else "natural-docs")
                if is_c:
                    menus={k:v["names"] for k,v in pred["menus"].items()}
                    names=tuple(pred["candidate_sha256"])
                    ref=[{a:[x[i][0],*x[i][2:4]] for a,x in census[fam].items()} for i in range(24)]
                    vals,pairs=dense_cost(ref,names)
                    original=pred["tiers"]
                else:
                    menus={"all":NATURAL}
                    ix=pred["scopes"][scope]["rows"]
                    ref=[nt[panel+"/"+fam][i] for i in ix]
                    vals={a:average([x[i] for x in ref]) for i,a in enumerate(NATURAL)}
                    pairs={}
                    for j,(a,b) in enumerate(itertools.combinations(NATURAL,2)):
                        pairs[a+"/"+b]=[average([x[6+2*j+h] for x in ref]) for h in (0,1)]
                    original=pred["scopes"][scope]["tiers"]
                yield group,panel,fam,scope,menus,vals,pairs,original,tiers,(
                    mix["panel"] if scope=="all" else mix["documents"][scope])
    post=read(HERE/"postlock.json")
    assert post["lock"]==QALOCK
    pure=read(STUDY/"publisher-qa/forecasts.json")["families"]
    for fam,item in post["qa"].items():
        titles=item["titles"]
        meta=pure[fam]
        assert meta["row_forecasts_sha256"]==item["row_forecasts_sha256"]
        mix=read(MIX/"qa"/(fam+"-forecast.json"))
        assert mix["candidates"]==meta["candidate_sha256"]
        for scope in ["all",*titles]:
            full=scope=="all"
            refs=list(titles.values()) if full else [titles[scope]]
            vals,pairs=dense_cost([x["ce"] for x in refs],PUBLISHERS)
            if full:
                org=meta["tiers"]
                sp={b:{m:y["bounds"] for m,y in t["sparse"].items()} for b,t in org.items()}
            else:
                org={b:{"paired":t["native"]} for b,t in refs[0]["bits"].items()}
                sp={b:t["sparse"] for b,t in refs[0]["bits"].items()}
            yield ("qa-panels" if full else "qa-titles"),"qa",fam,scope,{"all":PUBLISHERS},vals,pairs,org,sp,(
                mix["panel"] if full else mix["documents"][scope])


def worlds(post,lookup):
    out={}
    ws=post["worlds"]
    for key,w in ws["menus"].items():
        names=key.split("/")
        uu=[[],[],[]]
        for costs in ws["cost_bounds"].values():
            lows=[F(costs[a][0]) for a in names]
            highs=[F(costs[a][1]) for a in names]
            for i in range(3):
                uu[i].append(max(F(0),lows[i]-min(highs)))
        val,pi,dual=certified_game(uu)
        assert val>=F(w["randomized_lower"])>G
        upper={m:lookup[(key,m)] for m in ("sparse-offset","sparse-avx2")}
        assert val<=min(upper.values())
        out[key]={"worlds":len(uu[0]),"earlier_lower":w["randomized_lower"],
                  "lower":str(val),"verified_dual_prior":{a:str(p) for a,p in zip(ws["cost_bounds"],dual) if p},
                  "support_optimum_pi":list(map(str,pi)),"upper":{a:str(r) for a,r in upper.items()}}
    return out


def run(ledger_path=None):
    # Git checkouts may have CRLF on Windows; the registered byte string uses canonical LF.
    assert hashlib.sha256((HERE/"PROTOCOL.md").read_bytes().replace(b"\r\n",b"\n")).hexdigest()==PROTOCOL
    summary=defaultdict(dict)
    cases=[]
    closest=None
    witness_lookup={}
    ledger_hash=hashlib.sha256()
    file=ledger_path.open("xb") if ledger_path else None
    try:
        for group,panel,fam,scope,menus,truth,pairs,org,sp,mix in scopes():
            for key,actions in menus.items():
                names=tuple(sorted(actions))
                assert len(names)==len(set(names))==3
                dense=matrix(names,pairs)
                risk=[truth[a]-min(truth[n] for n in names) for a in names]
                for bit in ("4","8"):
                    readers={"native":org[bit]["paired"],**{"sparse-"+m:b for m,b in sp[bit].items()}}
                    if bit=="8":readers.update({"mixed-"+m:b for m,b in mix["bounds"].items()})
                    for mode,bounds in readers.items():
                        u=matrix(names,bounds)
                        pure=min(max(row) for row in u)
                        value,pi,prior=certified_game(u)
                        assert value<=pure
                        expected=sum(x*y for x,y in zip(pi,risk))
                        dense_bound=max(sum(x*y for x,y in zip(pi,col)) for col in zip(*dense))
                        assert expected<=dense_bound<=value, (group,panel,scope,names,bit,mode)
                        release=value<=G
                        gained=release and pure>G
                        if group=="designed" and fam=="smol135" and bit=="4" and mode in ("sparse-offset","sparse-avx2"):
                            witness_lookup[(key,mode)]=value
                        label=bit+"/"+mode
                        rec=summary[group].setdefault(label,dict(menus=0,fixed=0,lottery=0,gains=0,losses=0,
                            max_issued_dense_regret=None,max_gained_dense_regret=None,
                            lowest_gain_margin=None,family_gains={},strict_reductions=0,
                            strict_reductions_on_abstentions=0,minimum_unreleased_bound=None,
                            max_reduction_on_abstentions=0.))
                        rec["menus"]+=1
                        rec["fixed"]+=int(pure<=G)
                        rec["lottery"]+=int(release)
                        rec["gains"]+=int(gained)
                        rec["strict_reductions"]+=int(value<pure)
                        if not release:
                            rec["strict_reductions_on_abstentions"]+=int(value<pure)
                            rec["max_reduction_on_abstentions"]=max(rec["max_reduction_on_abstentions"],float(pure-value))
                            if rec["minimum_unreleased_bound"] is None or float(value)<rec["minimum_unreleased_bound"]:
                                rec["minimum_unreleased_bound"]=float(value)
                        if release:
                            rec["max_issued_dense_regret"]=max(rec["max_issued_dense_regret"] or 0.,float(expected))
                        if gained:
                            rec["max_gained_dense_regret"]=max(rec["max_gained_dense_regret"] or 0.,float(expected))
                            margin=float(G-value)
                            if rec["lowest_gain_margin"] is None or rec["lowest_gain_margin"]>margin:rec["lowest_gain_margin"]=margin
                            rec["family_gains"][fam]=1+rec["family_gains"].get(fam,0)
                        row=dict(group=group,panel=panel,family=fam,scope=scope,menu=key,names=names,reader=label,
                              fixed=float(pure),value=str(value),pi=list(map(str,pi)),dual=list(map(str,prior)),
                              release=release,expected_dense=float(expected),actual_upper=str(dense_bound))
                        if gained:cases.append(row)
                        if closest is None or abs(value-G)<closest[0]:closest=(abs(value-G),row)
                        blob=(json.dumps(row,separators=(",",":"),sort_keys=True)+"\n").encode()
                        ledger_hash.update(blob)
                        if file:file.write(blob)
    finally:
        if file:file.close()
    cross=worlds(read(HERE/"postlock.json"),witness_lookup)
    return dict(protocol_sha256=PROTOCOL,qa_lock=QALOCK,summary=summary,cases=cases,witnesses=cross,
                nearest_threshold_distance=str(closest[0]),nearest_threshold_case=closest[1],ledger_sha256=ledger_hash.hexdigest(),
                input_sha256=used)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Run without -O")
    cli=argparse.ArgumentParser()
    cli.add_argument("--ledger",type=Path)
    cli.add_argument("--out",type=Path,default=HERE/"results.json")
    args=cli.parse_args()
    res=run(args.ledger)
    blob=(json.dumps(res,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if args.out.exists():assert blob==args.out.read_bytes()
    else:args.out.write_bytes(blob)
    print("Verified",res["ledger_sha256"])
    for group,methods in res["summary"].items():
        print(group,{k:(v["fixed"],v["lottery"],v["menus"]) for k,v in methods.items()})

