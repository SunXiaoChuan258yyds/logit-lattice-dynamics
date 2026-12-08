"""Write the three registered multinomial count files for Flash; replay every document choice."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import importlib.util
from pathlib import Path
import struct
import sys
from time import monotonic

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import transfer as old
SRC=old.SAMPLE/"multinomial"
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m
common=module("registered_qwen_multinomial",SRC/"measure.py")
RATES=common.RATES
CAPS=(62336,44601)
np=old.np


def fraction(x):
    return F(int(x["numerator"]),int(x["denominator"]))


def run(first):
    origin,valid,rows,official=old.records()
    old_files=old.load(old.HERE/"archives.json")["archives"]
    prior=old.load(old.HERE/"results.json")
    assert (old_files["count"]["bytes"],old_files["nearest"]["bytes"])==CAPS
    logits=old.logits(valid,rows) if not first else {}
    repeats=1 if first else 128
    buffers={q:[bytearray(common.HEADER.pack(b"QCOUNT01",2,q,10)) for _ in range(repeats)] for q in RATES}
    observed={};allrows=[]
    begin=monotonic()
    with old.kernel() as (weights,norm,meta):
        for c in sorted({c for c,j in rows}):
            keys=[k for k in rows if k[0]==c]
            header=old.frame(c,[p for _,p in keys],[rows[k]["target"] for k in keys],origin,old.V)
            for group in buffers.values():
                for b in group:b.extend(header)
            for key in keys:
                row=rows[key]
                _,position=key
                ids,w,mass,_,_=old.levels(weights(row["raw"],old.V))
                assert len(ids)==row["active"]
                cut,other=common.alias(w);size=common.rates(mass)
                allrows.append(dict(chunk=c,position=position,case=row["case"],target=row["target"],mass_ticks=mass,draw_counts=size))
                if not first:
                    a,b=logits[key]["A"],logits[key]["B"]
                    ca,cb=norm(a),norm(b)
                    for who,z,C in (("A",a,ca),("B",b,cb)):
                        assert float(np.float32(C-z[row["target"]]))==row["truth"][who]["nll"]
                    part=np.r_[a[ids],b[ids],np.float32(ca),np.float32(cb)]
                    nonzero=part[part!=0]
                    shift=max(0,min(149,24-int(np.frexp(nonzero)[1].min()))) if len(nonzero) else 0
                    vals=common.ticks(part,shift)
                    if vals.dtype!=object and int(np.max(np.abs(vals),initial=0))>=2**60:vals=vals.astype(object)
                    d=vals[len(ids):2*len(ids)]-vals[:len(ids)]
                    dc=int(vals[-2])-int(vals[-1])
                    if size[RATES[0]]*int(np.max(np.abs(d),initial=0))>=2**62:d=d.astype(object)
                    unit=old.MASS_UNIT<<shift
                    d1=sum(int(t)*int(v) for t,v in zip(w,d)); d2=sum(int(t)*int(v)**2 for t,v in zip(w,d))
                    g=F(row["truth"]["A"]["kld"])-F(row["truth"]["B"]["kld"])
                    native_mean=F(mass*dc+d1,unit)
                    result={q:([],F(mass*d2-d1*d1,unit**2*size[q]) if size[q] else F(0)) for q in RATES}
                    observed[key]=(g,native_mean,result)
                for rep in range(repeats):
                    for q,y in common.sample(c,position,rep,cut,other,mass,size):
                        packet=old.packet(mass,ids,y,v=old.V)
                        length,=struct.unpack_from("<I",packet)
                        assert length+4==len(packet)
                        buf=buffers[q][rep];buf.extend(struct.pack("<II",length+4,size[q]));buf.extend(packet[4:])
                        if not first:
                            r=size[q]
                            result[q][0].append(F(mass*(dc*r+int(np.dot(d,y))),unit*r) if r else F(0))
            if not first:print("completed document",c,"seconds",round(monotonic()-begin,1),flush=True)
    info={}
    for q in RATES:
        lengths=[];digests=[]
        for i,buf in enumerate(buffers[q]):
            buf.extend(sha256(buf).digest())
            lengths.append(len(buf));digests.append(sha256(buf).hexdigest())
            if i==0:
                path=HERE/f"first-{q}.mwc"
                if path.exists() and path.read_bytes()!=buf:raise ValueError("First archive changed")
                path.write_bytes(buf)
        info[q]=dict(file=path.name,wire_bytes=lengths,wire_sha256=digests)
    if first:
        old.save(HERE/"first-files.json",dict(frame_sha256=origin,rows=allrows,archives=info))
        print([(q,x["wire_bytes"][0]) for q,x in info.items()]);return
    first_rec=old.load(HERE/"first-files.json")
    assert all(first_rec["archives"][str(q)]["wire_sha256"][0]==info[q]["wire_sha256"][0] for q in RATES)
    pairs={"all":list(rows)}
    pairs.update({r["case"]:[k for k in rows if rows[k]["case"]==r["case"]] for r in rows.values()})
    choices={}
    for cap in CAPS:
        selected=[next((q for q in RATES if info[q]["wire_bytes"][i]<=cap),0) for i in range(repeats)]
        byte_count=[info[q]["wire_bytes"][i] if q else old_files["nearest"]["bytes"] for i,q in enumerate(selected)]
        digests=[info[q]["wire_sha256"][i] if q else old_files["nearest"]["sha256"] for i,q in enumerate(selected)]
        assert max(byte_count)<=cap
        choices[cap]=dict(selection=selected,wire_bytes=byte_count,wire_sha256=digests,scopes={})
    for case,keys in pairs.items():
        n=len(keys)
        gold=sum(observed[k][0] for k in keys)/n
        expectation=sum(observed[k][1] for k in keys)/n
        reference=prior["scopes"][case]["methods"]
        assert common.exact(gold)==reference["count"]["native"] and common.exact(expectation)==reference["count"]["expectation"]
        terminal=fraction(reference["nearest"]["first_physical"])
        drawsets={}
        for q in RATES:
            drawsets[q]=[sum(observed[k][2][q][0][i] for k in keys)/n for i in range(repeats)]
            variance=sum(observed[k][2][q][1] for k in keys)/n**2
            info[q].setdefault("scopes",{})[case]=dict(rows=n,native=common.exact(gold),linear=common.exact(expectation),
                variance=common.exact(variance),sd=float(variance)**.5,**common.menu_summary(drawsets[q],gold))
        for cap in CAPS:
            selected=choices[cap]["selection"]
            yy=[drawsets[q][i] if q else terminal for i,q in enumerate(selected)]
            choices[cap]["scopes"][case]=dict(rows=n,native=common.exact(gold),**common.menu_summary(yy,gold))
    out=dict(registration="de2e8ccae00480265b15e7ec3a8909839ed8bc0a",frame_sha256=origin,rows=allrows,runtime=meta,
             numpy=np.__version__,repeats=repeats,fixed=info,capped=choices)
    old.save(HERE/"results.json",out)
    for cap,x in choices.items():
        agg=x["scopes"]["all"]
        print(cap,{q:x["selection"].count(q) for q in (*RATES,0)},agg["mean_absolute_error"],agg["strict_flips"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first",action="store_true")
    run(p.parse_args().first)
