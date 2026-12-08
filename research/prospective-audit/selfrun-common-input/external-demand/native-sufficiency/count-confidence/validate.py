"""Validate issued intervals afterwards against isolated original native and unrounded score receipts."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import itertools
import json

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def f(x):
    return F(int(x["numerator"]),int(x["denominator"]))


def references():
    qwen=read(HERE.parent/"random-workload/results.json")
    out={"qwen/"+"-".join(x["pair"]):(f(x["machine"]),f(x["linear_expectation"]),f(x["physical_first"]["contrast"]))
         for x in qwen["pairs"]}
    flash=read(HERE.parents[1]/"flash-next/count-transfer/results.json")
    out.update({"flash/"+name:(f(x["methods"]["count"]["native"]),f(x["methods"]["count"]["expectation"]),
                               f(x["methods"]["count"]["first_physical"])) for name,x in flash["scopes"].items()})
    return out


def fixture():
    # Hiding the range of a coordinate whose realized count is zero loses coverage.
    weights=(F(1,4),F(3,4))
    coeff=(F(-1),F(1))
    truth=sum(p*c for p,c in zip(weights,coeff))
    failure=F(0)
    for bits in itertools.product((0,1),repeat=2):
        prob=F(1)
        for p,b in zip(weights,bits):
            prob*=p if b else 1-p
        if not any(bits) and truth!=0:
            failure+=prob
    assert failure==F(3,16)>F(1,20)
    return str(failure)


def run():
    raw=(HERE/"intervals.json").read_bytes()
    data=json.loads(raw)
    sources=references()
    assert set(sources)==set(data["requests"]) and len(sources)==14
    scopes={}
    counts={}
    for name,result in data["requests"].items():
        g,m,old=sources[name]
        assert abs(g-m)<=f(result["machine_guard"])
        assert f(result["methods"]["midranges"]["estimate"])==old
        methods={}
        for center,scores in result["methods"].items():
            slots={}
            for fam,x in scores["intervals"].items():
                lo,hi=f(x["lower"]),f(x["upper"])
                outcome=x["gamma_choice"]
                excess=max(F(0),g) if outcome=="A" else max(F(0),-g) if outcome=="B" else None
                within=lo<=g<=hi
                right=(x["strict_winner"]=="A" and g<0) or (x["strict_winner"]=="B" and g>0)
                slots[fam]=dict(contains_actual=within,strict_choice_correct=right if x["strict_winner"] else None,
                                  actual_excess_if_released=float(excess) if excess is not None else None)
                total=counts.setdefault(center+"/"+fam,dict(intervals=0,covered=0,strict=0,released=0,abstentions=0,
                                                            strict_errors=0,over_gamma_on_release=0))
                total["intervals"]+=1
                total["covered"]+=within
                total["strict"]+=x["strict_winner"] is not None
                total["strict_errors"]+=x["strict_winner"] is not None and not right
                total["released"]+=outcome is not None
                total["abstentions"]+=outcome is None
                total["over_gamma_on_release"]+=excess is not None and excess>=F(1,10000)
            methods[center]=slots
        scopes[name]=dict(actual_native=float(g),actual_linear=float(m),actual_numerical_residual=float(m-g),methods=methods)
    out=dict(intervals_sha256=hashlib.sha256(raw).hexdigest(),post_issue_truth_checks=scopes,summaries=counts,
             sampled_support_only_counterexample_miss_probability=fixture())
    (HERE/"validation.json").write_bytes((json.dumps(out,indent=2)+"\n").encode())
    print(counts)


if __name__=="__main__":
    run()

