"""Measure complete local packet conversion and reads, with warm filesystem cache."""
import argparse
from statistics import median
import struct
import sys
from time import perf_counter

from sources import HERE, RAW, read, save, sha
sys.path.insert(0,str(HERE.parent/"cross-evaluator"))
from codec import pack, retained, unpack


def pipeline(path, source_kind, action, dest=None, visit_row=None):
    raw=path.read_bytes()
    magic,version,n=struct.unpack_from("<4sII",raw)
    assert magic==b"NHP7" and version==1 and n==4
    out=[]; directory=bytearray(); cursor=12+n*16; restored=[]
    for i in range(n):
        c,size,off=struct.unpack_from("<IIQ",raw,12+16*i)
        frame=raw[off:off+size];tag,v,fc,count=struct.unpack_from("<4sIII",frame)
        assert fc==c and tag==b"BPC1" and count==2
        pos=48+8*count;header=frame[:pos];body=bytearray(header);width=8+2*(v+v%2)
        for k in range(count):
            _,target=struct.unpack_from("<II",header,48+8*k)
            if source_kind=="raw":
                row=frame[pos:pos+width];pos+=width
            else:
                sz=4+struct.unpack_from("<I",frame,pos)[0]
                row=unpack(frame[pos:pos+sz],v);pos+=sz
            if visit_row is not None:
                visit_row(c,k,target,row)
            if action=="read":
                restored.append(row)
            else:
                body.extend(pack(retained(row,target,v)[0] if action=="effective" else row))
        assert pos==len(frame)
        if action!="read":
            out.append(body);directory.extend(struct.pack("<IIQ",c,len(body),cursor));cursor+=len(body)
    if action=="read":
        return restored
    result=raw[:12]+directory+b"".join(out)
    dest.write_bytes(result)
    return result


def main(output):
    results=[]
    for p in read(HERE/"holdout.json")["panels"]:
        folder=RAW/p["object_sha"]
        steps=[("raw","full"),("raw","effective"),("full","effective"),("full","read"),("effective","read")]
        times={s:[] for s in steps};outputs={}
        for repeat in range(3):
            for source_kind,action in steps[repeat:]+steps[:repeat]:
                src=folder/f"holdout-{source_kind}.nhp"; dest=folder/"bench-output.nhp"
                t=perf_counter(); value=pipeline(src,source_kind,action,dest)
                times[source_kind,action].append(perf_counter()-t)
                if action=="read":
                    assert len(value)==8
                    digest=sha(b"".join(value))
                    if source_kind in outputs:assert digest==outputs[source_kind]
                    outputs[source_kind]=digest
                else:assert sha(value)==p["panel_sha256"][action]
        results.append(dict(repo=p["repo"],seconds={f"{s}-to-{a}":dict(observed=t,median=median(t)) for (s,a),t in times.items()}))
    save(output,results)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default="local-cost-remeasurement.json")
    main(HERE/parser.parse_args().output)
