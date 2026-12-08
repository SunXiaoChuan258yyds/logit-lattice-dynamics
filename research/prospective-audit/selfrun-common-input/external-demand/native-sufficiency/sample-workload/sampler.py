"""Candidate-independent categorical cache writer, with exact integer inverse CDF sampling."""
import hashlib
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE.parent / "random-workload"
sys.path.insert(0,str(WEIGHTS))
from writer import V, CROSS, kernel, levels, load, np, save, sha, source

BUDGETS = (243836,194194)
REPEATS = 128
HEADER = struct.Struct("<8sIIII32s")
DIRECTORY = struct.Struct("<IIIQI")
MASS_UNIT = 1 << 47


def allocation(cap,rows=64):
    fixed = HEADER.size + rows*DIRECTORY.size + 32
    return ((cap-fixed)//rows)*8//18


def row_samples(c, j, ticks, total, k):
    if total == 0:
        return np.zeros((REPEATS,k),dtype="<u4")
    cdf=np.cumsum(ticks,dtype=np.uint64)
    assert int(cdf[-1]) == total
    mask=np.uint64((1 << (total-1).bit_length())-1)
    out=np.empty((REPEATS,k),dtype="<u4")
    for repeat in range(REPEATS):
        rng=np.random.PCG64(np.random.SeedSequence([20261209,c,j,repeat]))
        at=0
        while at<k:
            ranks=rng.random_raw(k-at) & mask
            accepted=ranks[ranks<np.uint64(total)]
            out[repeat,at:at+len(accepted)]=np.searchsorted(cdf,accepted,side="right")
            at+=len(accepted)
    return out


def packed_ids(ids):
    # Each row starts on a fresh byte. Groups of four IDs occupy nine bytes.
    n,k=ids.shape
    full=(k+3)//4
    padded=np.zeros((n,full*4),dtype="<u4")
    padded[:,:k]=ids
    a,b,c,d=[padded[:,j::4] for j in range(4)]
    chunks=np.empty((n,full,9),dtype=np.uint8)
    for j,part in enumerate((a,a>>8,(a>>16)|(b<<2),b>>6,(b>>14)|(c<<4),c>>4,(c>>12)|(d<<6),d>>2,d>>10)):
        chunks[:,:,j]=part & 255
    return chunks.reshape(n,-1)[:,:(18*k+7)//8]


def write():
    frame=load(CROSS/"ranges.json")
    digest=bytes.fromhex(frame["native_hub_sha256"])
    ks=[allocation(cap) for cap in BUDGETS]
    assert ks==[1681,1336] and HEADER.size==56 and DIRECTORY.size==24
    sizes=[(18*k+7)//8 for k in ks]
    heads=[bytearray(HEADER.pack(b"QSAMPLE1",V,64,k,18,digest)) for k in ks]
    bodies=[[bytearray() for _ in range(REPEATS)] for cap in BUDGETS]
    with kernel() as (weights,_,runtime):
        for i,(chunk,pos,target,raw,active) in enumerate(source()):
            ids,ticks,mass,_,_=levels(weights(raw,V))
            assert active==len(ids)
            ranks=row_samples(chunk,pos,ticks,mass,ks[0])
            tokens=ids[ranks] if mass else ranks
            for bi,k in enumerate(ks):
                heads[bi].extend(DIRECTORY.pack(chunk,pos,target,mass,HEADER.size+64*DIRECTORY.size+i*sizes[bi]))
                chunks=packed_ids(tokens[:,:k])
                for rep in range(REPEATS):
                    bodies[bi][rep].extend(chunks[rep].tobytes())
    archives=[]
    for cap,k,head,streams in zip(BUDGETS,ks,heads,bodies):
        identities=[]
        assert len(head)==HEADER.size+64*DIRECTORY.size
        for rep,body in enumerate(streams):
            wire=head+body
            wire.extend(hashlib.sha256(wire).digest())
            assert len(wire)==len(head)+64*((18*k+7)//8)+32<=cap
            identities.append(sha(wire))
            if rep==0:
                name=f"first-{cap}.qsa"
                path=HERE/name
                if path.exists() and path.read_bytes()!=wire:
                    raise ValueError("Conflicting first archive")
                path.write_bytes(wire)
        archives.append(dict(cap=cap,k=k,actual_bytes=len(wire),file=name,all_record_sha256=identities))
    result=dict(seed=20261209,rows=64,source_sha256=digest.hex(),archives=archives,runtime=runtime)
    save(HERE/"archives.json",result)
    print([(a["k"],a["actual_bytes"]) for a in archives],flush=True)


if __name__=="__main__":
    write()
