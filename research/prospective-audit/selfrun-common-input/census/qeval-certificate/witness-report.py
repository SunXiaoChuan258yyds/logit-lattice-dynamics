"""Recompute physical ambiguity counts and common-prior bounds from the compact witness records."""
import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations, product
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
STUDY=HERE.parents[1]
sys.path.insert(0,str(STUDY))
import recompute as base

PROTOCOL = "cbbeddc29f13b48d1a9fcbe1c09316f0f9ddd4513a5f14feb248bce2799a3d68"
LOCK = "c2a8f665f738f72d62e3b90a6042b4271a6967ac"
THRESHOLD = Fraction(10001,100000000)


def down(value):
    if value <= 0:
        return 0.
    result=float(value)
    return result if Fraction(result)<=value else math.nextafter(result,-math.inf)


def menu_evidence(records, names):
    chosen={a:(Fraction(0),None) for a in names}
    identifiers={"original":"original"}
    for a,b in permutations(names,2):
        record=records[a+"/"+b]
        identifiers[a+"/"+b]=("original" if record["recipe"]=="."*24 else record["world_sha256"])
        for field,world in (("original_gap","original"),("witness_gap",a+"/"+b)):
            lo,hi=map(Fraction,record[field])
            base.require(lo<=hi,"Invalid contrast")
            for action,gap in ((a,lo),(b,-hi)):
                if gap>chosen[action][0]:
                    chosen[action]=(gap,world)
    g=[x[0] for x in chosen.values()]
    common=1/sum(1/z for z in g) if min(g)>0 else Fraction(0)
    weights={}
    if common:
        # All actions face this one prior on the same panel of compatible teachers.
        for value,world in chosen.values():
            identity=identifiers[world]
            weights[identity]=weights.get(identity,Fraction(0))+common/value
        base.require(sum(weights.values())==1,"Common prior not normalized")
    return dict(action_lower={k:down(z) for k,(z,_) in chosen.items()},
                supporting_worlds={k:w for k,(_,w) in chosen.items()},
                deterministic_lower=down(min(g)), randomized_lower=down(common),
                excluded_actions=sum(z>THRESHOLD for z in g), random_excluded=(common>THRESHOLD),
                common_prior={key:str(p) for key,p in weights.items()})


def scopes(family):
    pred=base.locked(f"census/records/{family}-forecast.json",base.CENSUS)
    names=pred["candidates"]
    groups=[[k for k in sorted(names) if names[k]["stratum"]==s] for s in base.STRATA]
    return list(product(*groups)),tuple(base.aliases(family)[k] for k in base.STRATA)


def analyze(path, ledger, partial=False):
    raw=json.loads(path.read_bytes())
    head=raw["header"]
    family=head["family"]
    base.require(head["protocol_sha256"]==PROTOCOL and head["torch"]=="2.6.0+cpu","Protocol/runtime binding")
    menus,initial=scopes(family)
    for key,w in raw["directions"].items():
        recipe=w["recipe"]
        base.require(len(recipe)==24 and set(recipe)<=set(".012") and len(w["world_sha256"])==64
                     and len(recipe)-recipe.count(".")<=w["writer_calls"]<=72,f"Invalid row recipe: {key}")
    results={}
    for panel in ("designed","panel1","panel2"):
        relevant=menus if panel=="designed" else [base.STRATA]
        for bit in (4,8):
            prefix=f"{panel}/{bit}/"
            directions={k[len(prefix):]:v for k,v in raw["directions"].items() if k.startswith(prefix)}
            attempts=sum(r["writer_calls"] for r in directions.values())
            rows_accepted=sum(sum(c!="." for c in r["recipe"]) for r in directions.values())
            totals=Counter()
            special={}
            positive={}
            lower=[]
            for menu in relevant:
                if any(a+"/"+b not in directions for a,b in permutations(menu,2)):
                    base.require(partial, f"Missing direction for {menu}")
                    continue
                proof=menu_evidence(directions,menu)
                k="/".join(menu)
                totals["menus_checked"]+=1
                totals["excluded_actions"]+=proof["excluded_actions"]
                totals["all_deterministic"]+=proof["excluded_actions"]==3
                totals["all_randomized"]+=proof["random_excluded"]
                totals["menus_with_"+str(proof["excluded_actions"])+"_excluded"]+=1
                if panel!="designed" or menu==initial or (family=="smol135" and menu==("block-05","block-13","block-24")):
                    special[k]=proof
                if proof["excluded_actions"]==3:
                    positive[k]=proof
                lower.append((proof["deterministic_lower"],proof["randomized_lower"]))
                if ledger is not None:
                    ledger.write(json.dumps(dict(family=family,panel=panel,bits=bit,menu=k,**proof),separators=(",",":"))+"\n")
            results[f"{panel}/{bit}"]=dict(denominator=len(relevant),**dict(totals),
                considered_directions=len(directions),eligible_rows=24*len(directions),alternative_writer_calls=attempts,
                accepted_rows=rows_accepted,fallback_rows=24*len(directions)-rows_accepted,
                deterministic_range=[min(x[0] for x in lower),max(x[0] for x in lower)] if lower else [],
                randomized_range=[min(x[1] for x in lower),max(x[1] for x in lower)] if lower else [],
                primary_menus=special,positive_menus=positive)
    return family,dict(artifact_sha256=base.digest(path),tests=results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifacts",nargs="*",type=Path)
    p.add_argument("--partial",action="store_true",help="Allow missing directions for a progress snapshot")
    p.add_argument("--ledger",type=Path,help="Write per-menu witnesses and exact common priors to a new JSONL")
    p.add_argument("--json",type=Path,help="Write or verify a compact summary JSON")
    a=p.parse_args()
    paths=a.artifacts or [HERE/f"witness-{family}.json" for family in base.FAMILIES]
    base.require(base.digest(HERE/"witness-protocol.md")==PROTOCOL,"Protocol differs")
    f=a.ledger.open("x",encoding="utf8",newline="\n") if a.ledger is not None else None
    try:
        families=dict(analyze(path,f,a.partial) for path in paths)
    finally:
        if f is not None:
            f.close()
    report=dict(protocol_commit=LOCK,protocol_sha256=PROTOCOL,families=families)
    if a.json:
        raw=(json.dumps(report,indent=2,allow_nan=False)+"\n").encode()
        if a.json.exists():
            base.require(raw==a.json.read_bytes(), "Existing witness summary differs")
        else:
            with a.json.open("xb") as dest:
                dest.write(raw)
    for family,item in families.items():
        for scope,s in item["tests"].items():
            print(family,scope, "menus",s.get("menus_checked",0),"/",s["denominator"],
                  "det",s.get("all_deterministic",0),"random",s.get("all_randomized",0),
                  "writer calls",s["alternative_writer_calls"],"changed rows",s["accepted_rows"])


if __name__=="__main__":
    main()
