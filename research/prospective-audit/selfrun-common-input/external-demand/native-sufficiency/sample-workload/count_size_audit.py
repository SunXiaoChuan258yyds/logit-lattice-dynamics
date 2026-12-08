"""Re-encode every old stochastic count realization with its existing writer to measure its actual bytes."""
from itertools import groupby
from statistics import median

from sampler import BUDGETS,CROSS,HERE,REPEATS,WEIGHTS,kernel,levels,load,save,source
from writer import HEADER,Q,V,counts,frame,packet,sha,stream


def run():
    previous=load(WEIGHTS/"archives.json")
    original=(WEIGHTS/"stochastic.rwc").read_bytes()
    manifest=load(CROSS/"ranges.json")
    buffers=[bytearray(HEADER.pack(b"QCOUNT01",0,Q,len(manifest["chunks"]))) for _ in range(REPEATS)]
    with kernel() as (weights,_,meta):
        assert meta==previous["runtime"]
        for chunk,group in groupby(source(),key=lambda x:x[0]):
            rows=list(group)
            h=frame(chunk,[r[1] for r in rows],[r[2] for r in rows],previous["source_sha256"],V)
            for buf in buffers:
                buf.extend(h)
            for c,pos,target,raw,active in rows:
                ids,_,mass,base,res=levels(weights(raw,V))
                assert len(ids)==active
                rng=stream(c,pos)
                for rep in range(REPEATS):
                    y=counts(rng,base,res,1)[0]
                    buffers[rep].extend(packet(mass,ids,y))
    import hashlib
    for buf in buffers:
        buf.extend(hashlib.sha256(buf).digest())
    assert buffers[0]==original
    sizes=[len(b) for b in buffers]
    estimates=load(WEIGHTS/"results.json")["pairs"]
    caps={}
    for cap in BUDGETS:
        accepted=[i for i,size in enumerate(sizes) if size<=cap]
        subsets=[]
        for menu in estimates:
            truth=menu["machine"]["value"]
            x=[menu["estimated_contrasts"][i] for i in accepted]
            subsets.append(dict(pair=menu["pair"],conditional_MAE=sum(abs(v-truth) for v in x)/len(x) if x else None,
                                strict_flips=sum(v*truth<0 for v in x) if x else None))
        caps[str(cap)]=dict(within_cap=len(accepted),accepted_indices=accepted,conditional=subsets)
    record=dict(draws=REPEATS,sizes=sizes,sha256=[sha(b) for b in buffers],first_equal_to_archived=True,
                min=min(sizes),max=max(sizes),median=median(sizes),caps=caps)
    save(HERE/"count-size-audit.json",record)
    print(record["min"],record["median"],record["max"],[caps[str(cap)]["within_cap"] for cap in BUDGETS])


if __name__=="__main__":
    run()
