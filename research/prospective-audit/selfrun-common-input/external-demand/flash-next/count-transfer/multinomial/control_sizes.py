"""Replay the original Flash count writer on its original seeds and cap it using its original nearest file."""
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import transfer as old


def main():
    origin,valid,rows,official=old.records()
    metadata=old.load(old.HERE/"archives.json")["archives"]
    truth=old.load(old.HERE/"results.json")["scopes"]
    holders=[bytearray(old.writer.HEADER.pack(b"QCOUNT01",0,old.Q,10)) for _ in range(128)]
    with old.kernel() as (weights,_,_):
        for c in sorted({c for c,j in rows}):
            keys=[k for k in rows if k[0]==c]
            frame=old.frame(c,[j for _,j in keys],[rows[k]["target"] for k in keys],origin,old.V)
            for buf in holders:buf.extend(frame)
            for key in keys:
                ids,t,mass,b,r=old.levels(weights(rows[key]["raw"],old.V))
                rng=old.stream(*key)
                for obj in holders:
                    y=old.counts(rng,b,r,1)[0]
                    obj.extend(old.packet(mass,ids,y,v=old.V))
    for buf in holders:buf.extend(sha256(buf).digest())
    assert holders[0]==(old.HERE/metadata["count"]["file"]).read_bytes()
    nearest=metadata["nearest"]
    assert sha256((old.HERE/nearest["file"]).read_bytes()).hexdigest()==nearest["sha256"]
    sizes=list(map(len,holders)); hashes=[sha256(b).hexdigest() for b in holders]
    out=dict(wire_bytes=sizes,wire_sha256=hashes,caps={})
    for cap in (62336,44601):
        accepted=[n<=cap for n in sizes]
        choices=[h if ok else nearest["sha256"] for h,ok in zip(hashes,accepted)]
        lengths=[n if ok else nearest["bytes"] for n,ok in zip(sizes,accepted)]
        assert max(lengths)<=cap
        scopes={}
        for case,data in truth.items():
            rand=data["methods"]["count"]
            g=F(int(rand["native"]["numerator"]),int(rand["native"]["denominator"]))
            nn=data["methods"]["nearest"]["first_physical"]["value"]
            values=[x if ok else nn for x,ok in zip(rand["estimated_contrasts"],accepted)]
            ties=sum(v==0 for v in values)
            flips=sum(v*g<0 for v in values)
            scopes[case]=dict(MAE=sum(abs(x-float(g)) for x in values)/len(values),strict_flips=flips,ties=ties,
                    regret_over_gamma=sum((x>0)!=(g>0) for x in values) if abs(g)>F(1,10000) else 0)
        out["caps"][cap]=dict(random_pass=sum(accepted),nearest_fallback=128-sum(accepted),wire_sha256=choices,
                              wire_bytes=lengths,scopes=scopes)
    old.save(HERE/"control-sizes.json",out)
    print(min(sizes),max(sizes),[(cap,s["random_pass"],s["scopes"]["all"]) for cap,s in out["caps"].items()])


if __name__=="__main__":
    main()
