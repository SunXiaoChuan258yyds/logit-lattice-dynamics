"""Verify reopened bounds against dense teacher/candidate arrays after blind evaluation."""
import hashlib
import itertools
import json
import math
import struct
from pathlib import Path

from codec import HEADER, REL, TAG, TINY, encode, np, pure_row, ref, shape, unpack_envelope
from evaluate import find_action
from frames import KEYS, RAW, read, scopes, source
from reversible_bounds import Supplemental, pair_sum, prepare_pair


def fallback_check():
    rng=np.random.default_rng(61409)
    v=32
    nb,k,stride=shape(v)
    mask=np.zeros(v,dtype="u1")
    mask[:k]=1
    row=struct.pack("<f",.3)+np.packbits(mask,bitorder="little").tobytes()+rng.random(k,dtype=np.float32).tobytes()
    data=HEADER.pack(b"BMPS",1,v,bytes(32))+row
    for kind in TAG:
        test=encode(data,rng.random((1,v),dtype=np.float32),kind)
        assert test == data and unpack_envelope(test) == (data,[])
    return True


def run(key):
    out=RAW/key
    w=read(out/"writer.json")
    r=read(out/"reader.json")
    td,packets,tsha,docs=source(key)
    assert ref.digest(td/"teacher.npy")==tsha
    z=np.load(td/"teacher.npy",mmap_mode="r")
    cd,hashes,groups=scopes(key)
    arrays={a:np.load(cd/(a+".npy"), mmap_mode="r") for a in hashes}
    for a in hashes:
        assert ref.digest(cd/(a+".npy"))==hashes[a]
    probs=[]
    for row in z:
        p,err,_=ref.certified_softmax(row)
        assert err <= REL/4
        probs.append((p,err))
    encs=checks=rows_recovered=0
    min_slack=math.inf
    bytes_total=0
    for doc,item in w["documents"].items():
        original=(packets/(doc+".pure")).read_bytes()
        bytes_total+=len(original)
        for kind in TAG:
            data=(out/(doc+"."+kind)).read_bytes()
            assert len(data)==len(original)
            pure,sides=unpack_envelope(data)
            assert pure==original
            rows_recovered+=item["n"]
            _,n,v,_=HEADER.unpack_from(pure)
            stride=shape(v)[2]
            for j,side in enumerate(sides):
                box=Supplemental(pure[HEADER.size+j*stride:HEADER.size+(j+1)*stride],side,v)
                p,err=probs[item["start"]+j]
                # Independently compare the certified central values and all paid group masses.
                assert np.all(box.low <= p+TINY) and np.all(p <= box.high+TINY)
                actual=np.bincount(box.labels,weights=p,minlength=len(box.mass_low))
                assert np.all(box.mass_low <= actual+2**-38) and np.all(actual<=box.mass_high+2**-38)
                encs+=v
    # Independent angle for dense decisions: aggregate signed contrasts against a common reference.
    norms={}; scores={}
    for i,(p,_) in enumerate(probs):
        scores[i]={}
        for a,mat in arrays.items():
            _,_,part=ref.certified_softmax(mat[i])
            norms[i,a]=part
            zc=mat[i].astype(float)
            energy=pair_sum(p*zc)
            radius=(2*probs[i][1]+2**-40)*max(1.,float(np.max(np.abs(zc))))
            scores[i][a]=[math.nextafter(part[0]-energy-radius,-math.inf),
                          math.nextafter(part[1]-energy+radius,math.inf)]
    dense_intervals={}
    for name,bounds in r["row_bounds"].items():
        kind,idx,a,b=name.split("/")
        i=int(idx)
        pair=(i,a,b)
        if pair not in dense_intervals:
            c=prepare_pair(arrays[a][i],arrays[b][i],norms[i,a],norms[i,b])
            p,error=probs[i]
            margin=(2*error+2**-40)*max(1.,float(np.max(np.abs(c.d))))
            value=pair_sum(p*c.d)
            dense_intervals[pair]=[math.nextafter(value+c.offset[0]-margin,-math.inf),
                                   math.nextafter(value+c.offset[1]+margin,math.inf)]
        lo,hi=dense_intervals[pair]
        slack=min(lo-bounds[0],bounds[1]-hi)
        assert slack >= 0, (key,name,slack,bounds,[lo,hi])
        min_slack=min(min_slack,slack)
        checks+=1
    total=miss=0
    for label,indices,menus,base,mixed,_ in groups:
        part=r["scopes"][label]
        cost={a:ref.intervals([scores[i][a] for i in indices]) for a in hashes}
        for menu,names in menus.items():
            ref_action,margin=find_action(names,base)
            for kind in TAG:
                action=ref_action if ref_action is not None else part["results"][kind]["abstention_replay"][menu][0]
                if action is not None:
                    total+=1
                    rivals=[cost[action][1]-cost[b][0] for b in names if b!=action]
                    if max([0.]+rivals)>1e-4:
                        miss+=1
    assert miss==0
    data=dict(key=key,documents=len(docs),source_rows=len(z),source_bytes=bytes_total,
              exact_row_roundtrips=rows_recovered,checked_probability_coordinates=encs,
              tested_row_contrasts=checks,minimum_dense_slack=min_slack if checks else None,
              certified_actions_checked=total,false_releases=miss)
    (out/"verification.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print(key,checks,total,miss,flush=True)


if __name__=="__main__":
    import sys
    assert fallback_check()
    for key in sys.argv[1:] or KEYS:
        run(key)
