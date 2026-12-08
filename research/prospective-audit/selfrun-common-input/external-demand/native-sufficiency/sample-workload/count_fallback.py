"""Post-size-audit hard-budget control: use the framed nearest archive if the random count archive exceeds the cap."""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    old=HERE.parent/"random-workload"
    sizes=json.loads((HERE/"count-size-audit.json").read_bytes())
    count=json.loads((old/"results.json").read_bytes())
    nearest=count["archives"][1]
    wire=(old/nearest["file"]).read_bytes()
    assert len(wire)==nearest["bytes"]==194194 and sha256(wire).hexdigest()==nearest["sha256"]
    out={}
    for cap in (243836,194194):
        assert len(wire)<=cap
        accepted=[n<=cap for n in sizes["sizes"]]
        lengths=[n if ok else len(wire) for n,ok in zip(sizes["sizes"],accepted)]
        hashes=[h if ok else nearest["sha256"] for h,ok in zip(sizes["sha256"],accepted)]
        menus=[]
        for m in count["pairs"]:
            draws=[x if ok else m["physical_nearest"]["contrast"]["value"] for x,ok in zip(m["estimated_contrasts"],accepted)]
            t=m["machine"]
            truth=Fraction(int(t["numerator"]),int(t["denominator"]))
            assert all(x!=0 for x in draws)
            wrong=sum((x>0)!=(truth>0) for x in draws)
            menus.append(dict(pair=m["pair"],MAE=sum(abs(x-float(truth)) for x in draws)/len(draws),
                strict_flips=wrong,ties=0,regret_over_gamma=wrong if abs(truth)>Fraction(1,10000) else 0))
        out[str(cap)]=dict(draws=len(accepted),as_random=sum(accepted),nearest_fallback=len(accepted)-sum(accepted),
                           all_within_cap=all(x<=cap for x in lengths),output_bytes=lengths,output_sha256=hashes,menus=menus)
    p=HERE/"count-fallback.json"
    if p.exists():
        assert out==json.loads(p.read_bytes())
    else:
        p.write_bytes((json.dumps(out,indent=2)+"\n").encode("utf8"))
    for cap,v in out.items():
        print(cap,v["as_random"],v["nearest_fallback"],[float(f'{m["MAE"]:.5g}') for m in v["menus"]])


if __name__=="__main__":
    main()
