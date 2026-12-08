"""Retrospective independent checks of the already issued categorical intervals and all first-file points."""
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path

from validate import f, read, references

HERE=Path(__file__).resolve().parent
FLASH=HERE.parents[1]/"flash-next/count-transfer"
QWEN=HERE.parent/"sample-workload/multinomial"


def first_points(data):
    qwen=read(QWEN/"verification.json")["restored"]
    flash=read(FLASH/"multinomial/verification.json")["restored_scopes"]
    lists=read(FLASH/"results.json")["scopes"]
    out={}
    for pair in qwen["310400"]["contrasts"]:
        out["qwen/"+pair.replace("/","-")]={rate:f(qwen[rate]["contrasts"][pair]) for rate in data["archives"]["qwen"]}
    for case,row in lists.items():
        out["flash/"+case]={
            label:f(flash[label][case]["contrast"] if label.isnumeric() else row["methods"][label]["first_physical"])
            for label in data["archives"]["flash"]}
    return out


def empty():
    return dict(total=0,covered=0,strict=0,strict_errors=0,released=0,abstained=0,gamma_violations=0)


def run():
    wire=HERE/"categorical-intervals.json"
    data=read(wire)
    truth=references()
    first=first_points(data)
    assert set(first)==set(truth)==set(data["requests"])
    prior=read(HERE/"intervals.json")["requests"]
    cap_rows=read(HERE.parent/"random-workload/archives.json")["archives"]
    flash_caps=read(FLASH/"results.json")["archives"]
    caps={"qwen":[cap_rows[i]["bytes"] for i in (0,1)],"flash":[flash_caps[k]["bytes"] for k in ("count","nearest")]}
    budgets={}
    for source,arms in data["archives"].items():
        raw_cap=caps[source]
        budgets[source]=dict(original_caps=raw_cap,arms={})
        for label,archive in arms.items():
            charged=archive["bytes"]
            assert charged==archive["unaugmented_bytes"]+4
            budgets[source]["arms"][label]=dict(charged=charged,unspent_at_each_original_cap=[c-charged for c in raw_cap])
    breakdown=defaultdict(empty)
    combined=defaultdict(empty)
    misses={}
    for case,result in data["requests"].items():
        source=case.split("/")[0]
        g,d,_=truth[case]
        for label,scores in result.items():
            assert f(scores["point"])==first[case][label]
            eps=f(scores["machine_guard"])
            assert eps==f(prior[case]["machine_guard"]) and abs(g-d)<=eps
            for m,methods in scores["intervals"].items():
                for method,r in methods.items():
                    covered=f(r["lower"])<=g<=f(r["upper"])
                    strict=r["strict_winner"]
                    chosen=r["gamma_choice"]
                    regret=max(F(0),g if chosen=="A" else -g) if chosen else None
                    bad_strict=(strict=="A" and g>=0) or (strict=="B" and g<=0)
                    violation=regret is not None and regret>=F(1,10000)
                    for counters in (breakdown["/".join((source,label,m,method))],combined["/".join((m,method))]):
                        counters["total"]+=1
                        counters["covered"]+=covered
                        counters["strict"]+=strict is not None
                        counters["strict_errors"]+=bad_strict
                        counters["released"]+=chosen is not None
                        counters["abstained"]+=chosen is None
                        counters["gamma_violations"]+=violation
                    if not covered or bad_strict or violation:
                        misses["/".join((case,label,m,method))]=dict(actual=float(g),interval_covers=covered,
                                                                   wrong_strict=bad_strict,release_violation=violation)
    assert all(r["total"]==64 for r in combined.values())
    out=dict(intervals_sha256=sha256(wire.read_bytes()).hexdigest(),physical_points_exactly_recovered=64,
             identical_machine_guards=64,size_comparisons=budgets,combined=combined,by_rate=breakdown,
             observed_coverage_or_correctness_failures=misses,
             independent_point_receipts={str(p.relative_to(HERE.parents[1])):sha256(p.read_bytes()).hexdigest()
                                         for p in (QWEN/"verification.json",FLASH/"multinomial/verification.json",
                                                   FLASH/"verification.json",FLASH/"results.json")})
    (HERE/"categorical-validation.json").write_bytes((json.dumps(out,indent=2)+"\n").encode())
    print("Exact physical point and guard checks:",64,"each.",dict(combined))


if __name__=="__main__":
    run()
