"""Reopen bound public byte ranges and verify the original/effective row oracle at every sampled position."""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import numpy as np
from native_oracle import HERE,ROOT,compiled_oracle,subset
CROSS=HERE.parent/"cross-evaluator"
RAW=ROOT.parent/"public-bpw-replay"
sys.path.insert(0,str(CROSS))
from codec import retained

def body(a):
    return np.asarray(list(a.values()),"<f8").tobytes()

def run():
    meta=json.loads((CROSS/"ranges.json").read_bytes())
    hdr=(RAW/"header.bin").read_bytes()
    assert hashlib.sha256(hdr).hexdigest()==meta["header_sha256"] and hdr[:8]==b"_logits_"
    _,ctx,v,nc=struct.unpack_from("<8sIII",hdr)
    table=np.frombuffer(hdr,"<i4",offset=20).reshape(nc,ctx)
    sample={(int(c),j) for c,ls in meta["sample"].items() for j in ls}
    rows=[]
    with compiled_oracle() as oracle:
        for seg in meta["segments"]:
            chunk=seg["chunk"]
            wanted=[j for j in range(seg["first"],seg["stop"]) if (chunk,j) in sample]
            if not wanted:continue
            data=(RAW/"ranges"/seg["file"]).read_bytes()
            assert hashlib.sha256(data).hexdigest()==seg["sha256"]
            for j in wanted:
                beg=(j-seg["first"])*meta["row_bytes"]
                word=data[beg:beg+meta["row_bytes"]]
                _,lp,ids=subset(word,v);t=int(table[chunk,j+1])
                # A shifted vocabulary permutation of the actual public decoded row exercises all coordinates.
                # This is a check probe, separate from the six real candidate forwards.
                probe=np.roll(lp,1)
                x=oracle.score(probe,word,t)
                y=oracle.sparse_score(probe,ids,lp[ids],t,lp[t],int(lp.argmax()))
                masked,_=retained(word,t,v)
                z=oracle.score(probe,masked,t)
                assert body(x)==body(y)==body(z)
                rows.append(dict(chunk=chunk,position=j,active=len(ids),target=t,target_active=bool(lp[t]>-16),
                                 row_sha256=hashlib.sha256(word).hexdigest(),all_outputs_sha256=hashlib.sha256(body(x)).hexdigest()))
    assert len(rows)==64
    n=len(rows)
    # Direct upper bound for a sparse row: header, k, enumerated subset, codes, target code, and top ID when empty.
    # At k=0 the (possibly tied) teacher top ID must be supplied for same-top diagnostics.
    budget=8*v+64
    def sparse_bits(k):
        return 64+v.bit_length()+(math.comb(v,k)-1).bit_length()+16*k+16+(v-1).bit_length()*(k==0)
    a,b=0,v//2
    while a+1<b:
        k=(a+b)//2
        # log-gamma only locates the two integers; the boundary is then verified by exact binomials.
        logc=(math.lgamma(v+1)-math.lgamma(k+1)-math.lgamma(v-k+1))/math.log(2)
        if 64+v.bit_length()+math.ceil(logc)+16*k+16<=budget:a=k
        else:b=k
    assert sparse_bits(a)<=budget<sparse_bits(a+1)
    # For k>=V/2 the active codes already exhaust the payload budget.
    report=dict(native_sha256=meta["native_hub_sha256"],header_sha256=meta["header_sha256"],vocab=v,rows=rows,
                active_min=min(x["active"] for x in rows),active_median=float(np.median([x["active"] for x in rows])),
                active_max=max(x["active"] for x in rows),targets_inactive=sum(not x["target_active"] for x in rows),
                oracle_comparisons=2*n,bit_fields_considered=12,portable_8bit_row_budget=budget,largest_active_set_inside_8bit_budget=a,
                sparse_bits_below=sparse_bits(a),sparse_bits_above=sparse_bits(a+1))
    print({k:v for k,v in report.items() if k!="rows"})
    if "--save" in sys.argv:(HERE/"public-check.json").write_bytes((json.dumps(report,indent=2,sort_keys=True)+"\n").encode())
if __name__=="__main__":run()
