"""Write size-matched categorical histograms using exact integer teacher weights and OS coins."""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time

HERE=Path(__file__).resolve().parent
TRIAL=HERE.parent
sys.path.insert(0,str(TRIAL))
from plan import V,read,freeze,file_hash
from seal_records import native_row,oracle,kernel,levels,packet,frame,HEADER,np
from forward import load_frame
from categorical_wire import unpack
MULTI=TRIAL.parent/"native-sufficiency/sample-workload/multinomial"
sys.path.insert(0,str(MULTI))
from measure import alias,rates,RATES


def uniform(bound,size,dtype,digest):
    """Reject the short residue classes so accepted integers are exactly uniform."""
    dt=np.dtype(dtype)
    reject=(1<<(dt.itemsize*8))%bound
    result=np.empty(size,dtype=dt)
    start=0
    while start<size:
        blob=os.urandom((size-start)*dt.itemsize)
        digest.update(blob)
        words=np.frombuffer(blob,dtype=dt)
        good=words[words>=reject] % bound
        result[start:start+len(good)]=good
        start+=len(good)
    return result


def make():
    plan=read(TRIAL/"draw.json")
    teacher=read(TRIAL/"teacher.json")
    src=teacher["source_sha256"]
    _meta,tokens=load_frame()
    dest=HERE/"messages"
    dest.mkdir(exist_ok=True)
    all_blocks={}
    with kernel() as (weights,_,runtime):
        for c in plan["blocks"]:
            complete=dest/(str(c)+".json")
            if complete.exists():
                obj=read(complete)
                assert all(file_hash(dest/v["name"])==v["sha256"] for v in obj["tiers"].values())
                all_blocks[str(c)]=obj
                continue
            positions=plan["frames"][str(c)]["positions"]
            labels=[int(tokens[c,j+1]) for j in positions]
            body={q:bytearray(HEADER.pack(b"QCATMC01",2,q,1)+frame(c,positions,labels,src,V)) for q in RATES}
            digest=hashlib.sha256()
            start,cpu=time.perf_counter(),time.process_time()
            upper=-16.
            total_source=0
            for j in positions:
                raw=native_row(teacher["captured"],c,j)
                total_source+=len(raw)
                ids,w,mass,_,_=levels(weights(raw,V))
                _,lp,active=oracle.subset(raw,V)
                assert np.array_equal(active,ids)
                if len(active):
                    upper=max(upper,float(lp[ids].max()))
                    cut,other=alias(w)
                sizes=rates(mass)
                counts=np.zeros(len(ids),dtype=np.int64)
                previous=0
                for q in reversed(RATES):
                    n=sizes[q]-previous
                    if n:
                        columns=uniform(len(w),n,"<u4",digest)
                        coin=uniform(mass,n,"<u8",digest)
                        kept=np.where(coin<cut[columns],columns,other[columns])
                        counts+=np.bincount(kept.astype(np.int64),minlength=len(ids))
                    previous=sizes[q]
                    assert int(counts.sum())==previous
                    rowpacket=packet(mass,ids,counts)
                    body[q].extend(struct.pack("<II",len(rowpacket),previous))
                    body[q].extend(rowpacket[4:])
            tiers={}
            for q,b in body.items():
                b.extend(struct.pack("<f",upper));b.extend(hashlib.sha256(b).digest())
                _,end,origin,rows,rate,v=unpack(bytes(b),V,32)
                assert end==upper and origin==src and rate==q
                name=f"{c}-{q}.catcert"
                with (dest/name).open("xb") as fp:fp.write(b)
                tiers[str(q)]=dict(name=name,bytes=len(b),sha256=file_hash(dest/name))
            cap=(TRIAL/"messages"/(str(c)+".qcert")).stat().st_size
            chosen=next((q for q in RATES if tiers[str(q)]["bytes"]<=cap),0)
            obj=dict(block=c,actual_cap=cap,selected=chosen,tiers=tiers,source_bytes=total_source,
                     os_stream_sha256=digest.hexdigest(),wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu)
            freeze(complete,obj);all_blocks[str(c)]=obj
            print("categorical block",c,"rate",chosen,flush=True)
    freeze(HERE/"draws.json",dict(design="5b3545c",blocks=all_blocks,runtime=runtime))


if __name__=="__main__":
    make()
