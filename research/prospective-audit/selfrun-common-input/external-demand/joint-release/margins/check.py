"""Paired gates and mismatch prices from the saved 512 mathematical-score rows; standard library."""
from fractions import Fraction as F
from hashlib import sha256
from math import log1p, ulp
from pathlib import Path
from statistics import median
import json

HERE = Path(__file__).resolve().parent
JOINT = HERE.parent
KL = F(78,10000)
TOP = F(1,200)


def read(path):
    return json.loads(path.read_bytes())


def val(x):
    return F(float.fromhex(x))


def summarize():
    measured = read(HERE/"rows.json")
    release = read(JOINT/"results.json")
    for p in (JOINT/"candidate-tops.json", JOINT/"results.json",
              JOINT.parent/"block-holdout"/"teacher.json", JOINT.parent/"block-holdout"/"draw.json"):
        assert sha256(p.read_bytes()).hexdigest() == measured["source_sha256"][p.name]
    groups = measured["rows"]
    allrows = [r for block in groups.values() for r in block]
    assert len(allrows)==512 and len(groups)==16
    for row in allrows:
        p,q = map(float.fromhex,row["top"])
        t=(p-q)/(p+q)
        recomputed = p*log1p(t) + q*log1p(-t)
        # Independent libm implementations may differ in the last rounded bit.
        assert p>=q>0 and abs(float.fromhex(row["kappa"])-recomputed) <= 8*ulp(p+q)
    def certificate(pair,rows,orig):
        n=len(rows)
        a,b=pair.split("/")
        scores={name:sum(val(row["scores"][name]) for row in rows)/n for name in (a,b)}
        matches={name:sum(row["matches"][name] for row in rows) for name in (a,b)}
        required=(n-matches[b])+int(n*TOP)+1
        top=F(matches[b]-matches[a],n)
        assert F(orig["top_degradation"])==top
        actual=scores[a]-scores[b]
        assert ((actual<=KL and top<=TOP) == (orig["native"]=="pass"))
        if required>n:
            floor=None
        else:
            floor=sum(sorted(val(row["kappa"]) for row in rows)[:required])/n - scores[b]
            if top>TOP:
                assert actual >= floor-F(1,10**12)
        return dict(pair=pair,rows=n,matches=matches,required_mismatches=required,
                    reference_excess=float(scores[b]),mathematical_change=float(actual),
                    native_change=float(F(orig["truth"])), floor=float(floor) if floor is not None else None,
                    guarantees_at_allowance=floor is None or floor>KL,
                    guarantees_at_observed_change=floor is None or floor>actual,
                    native_kl_pass=F(orig["truth"])<=KL,native_joint_pass=orig["native"]=="pass",
                    agreement_loss=float(top))
    each=[dict(block=r["block"],**certificate(r["pair"],groups[str(r["block"])],r)) for r in release["decisions"]]
    pooled=[certificate(name,allrows,r) for name,r in release["pooled"].items()]
    def report(seq):
        floors=[r["floor"] for r in seq if r["floor"] is not None]
        return dict(total=len(seq),protected_at_allowance=sum(r["guarantees_at_allowance"] for r in seq),
                    protected_at_actual=sum(r["guarantees_at_observed_change"] for r in seq),
                    finite_floors=len(floors),min_floor=min(floors),max_floor=max(floors),
                    min_distance_to_allowance=min(abs(r["floor"]-float(KL)) for r in seq if r["floor"] is not None),
                    min_distance_to_observation=min(abs(r["floor"]-r["mathematical_change"]) for r in seq if r["floor"] is not None),
                    max_absolute_native_change_error=max(abs(r["mathematical_change"]-r["native_change"]) for r in seq),
                    native_kl_pass_joint_fail=sum(r["native_kl_pass"] and not r["native_joint_pass"] for r in seq))
    kappas=sorted(float.fromhex(r["kappa"]) for r in allrows)
    return dict(source=sha256((HERE/"rows.json").read_bytes()).hexdigest(),position_floor=dict(
        min=kappas[0],median=median(kappas),max=kappas[-1],exact_zeros=kappas.count(0.0)),
        block_summary=report(each),pooled_summary=report(pooled),blocks=each,pooled=pooled)


def main():
    result=summarize()
    path=HERE/"results.json"
    blob=(json.dumps(result,indent=2,allow_nan=False)+"\n").encode()
    if path.exists():
        assert path.read_bytes()==blob
    else:
        path.write_bytes(blob)
    for tag in ("position_floor","block_summary","pooled_summary"):
        print(tag,result[tag])


if __name__=="__main__":
    main()
