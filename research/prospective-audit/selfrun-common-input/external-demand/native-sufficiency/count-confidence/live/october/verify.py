"""Standard-library replay of public baselines, sealed messages, numerical intervals and all native row scores."""
from decimal import Decimal,localcontext
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
import re
import struct

HERE=Path(__file__).resolve().parent
EXTERNAL=HERE.parents[3]
FIELDS=("kld","kld_history","nll","nll_base","p_diff","same_top","nll2","nll_base2","nll_nll_base","kld2","p_diff2","p_diff4")


def read(p):
    return json.loads(p.read_bytes())


def sha(b):
    return hashlib.sha256(b).hexdigest()


def rat(o):
    return Fraction(int(o["numerator"]),int(o["denominator"]))


def main():
    predicted=read(HERE/"predictions.json")
    observed=read(HERE/"reveal.json")
    assert sha((HERE/"predictions.json").read_bytes())==observed["predictions_sha256"]
    inputs=predicted["inputs"]
    assert len(inputs)==6 and all("/scores/" not in s and "/packets/" not in s for s in inputs)
    public=EXTERNAL/"sources"
    roster=read(public/"maker-menus.json")["groups"]["qwen3.5-4b-q4_k_m"]
    records=read(public/"native-log-check.json")["records"]
    public_mean={}
    for r in roster:
        name=r["quant"]["publisher"]
        if name not in ("bartowski","unsloth"):
            continue
        key="A" if name=="bartowski" else "B"
        check=records[r["run_id"]]
        assert check["file_sha256"]==r["quant"]["sha256"]==predicted["candidate_bindings"][key]["weight_sha256"]
        raw=gzip.decompress((public/"public"/(r["run_id"]+".kld.log.gz")).read_bytes())
        assert sha(raw)==check["raw_log_sha256"]
        mean=re.findall(rb"Mean\s+KLD:\s*([\d.]+)",raw)[-1].decode()
        assert mean==check["native_mean"]
        public_mean[key]=Fraction(mean)
    rows=read(HERE/"native-rows.json")
    assert [r["position"] for r in rows]==list(range(384,767))
    true={}
    for key in "AB":
        stream=b"".join(struct.pack("<12d",*(r[key][f] for f in FIELDS)) for r in rows)
        assert sha(stream)==observed["row_stream_sha256"][key]
        true[key]=sum(Fraction(r[key]["kld"]) for r in rows)/len(rows)
        assert true[key]==rat(observed["native_mean"][key])
    gap=true["A"]-true["B"]
    assert gap==rat(observed["native_difference"])
    assert public_mean["A"]-public_mean["B"]==Fraction(predicted["baselines"]["external_mean_difference"])
    assert public_mean["A"]-public_mean["B"]-gap==rat(observed["baselines"]["public_full_corpus"]["point_error"])
    for label,fp in (("primary",HERE.parent/"first.qcert"),("secondary",HERE/"secondary.qcert")):
        b=fp.read_bytes()
        p=predicted["requests"][label]
        assert sha(b)==p["sha256"] and len(b)==p["bytes"] and hashlib.sha256(b[:-32]).digest()==b[-32:]
        point,eps,W=map(rat,(p["point"],p["machine_guard"],p["sum_squared_coefficients"]))
        result=observed["outcomes"][label]
        assert point-gap==rat(result["point_error"])
        for name,family in (("nominal95",1),("bonferroni975",2)):
            bound=p[name]
            radius=rat(bound["sampling_radius"])
            with localcontext() as c:
                c.prec=90
                value=Decimal(W.numerator)/W.denominator
                independent=(value*Decimal(40*family).ln()/2).sqrt()/Decimal(310400*383)
                rounded=Decimal(radius.numerator)/radius.denominator
                assert 0<=rounded-independent<Decimal("1e-18")
            lo,hi=rat(bound["lower"]),rat(bound["upper"])
            assert (point-radius-eps,point+radius+eps)==(lo,hi)
            assert result["intervals"][name]["covers"]==(lo<=gap<=hi)
            strict="B" if lo>0 else "A" if hi<0 else None
            eligible=[k for k,ok in (("A",hi<Fraction(1,10000)),("B",lo>-Fraction(1,10000))) if ok]
            assert bound["strict_winner"]==strict and bound["gamma_eligible"]==eligible
            choice=bound["gamma_choice"]
            if choice:
                excess=max(Fraction(0),gap if choice=="A" else -gap)
                assert choice in eligible and excess==rat(result["intervals"][name]["actual_excess"])
            else:
                assert not eligible
    print("Verified both public log baselines, two authenticated messages, four interval decisions and 9192 native FP64 fields.")


if __name__=="__main__":
    main()
