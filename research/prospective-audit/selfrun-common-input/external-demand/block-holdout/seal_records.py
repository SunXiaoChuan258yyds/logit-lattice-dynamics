"""Create the first separate block messages and size-matched exact native prefixes before candidate forwards."""
from hashlib import sha256
import json
import os
import struct
import sys
import time

from plan import HERE,RAW,PUBLIC,CROSS,DEPOT,V,read,freeze,file_hash
CONF=PUBLIC/"native-sufficiency/count-confidence"
sys.path.insert(0,str(CONF))
from wire import HEADER,MAGIC,Q,open_record
from writer import frame,kernel,levels,packet,np
from runtime import oracle
from codec import pack,retained,unpack


def native_row(ledger,c,j):
    seg=next(s for s in ledger if s["chunk"]==c and s["start"]<=j<s["start"]+4)
    width=seg["bytes"]//4
    with (RAW/"teacher"/seg["file"]).open("rb") as src:
        src.seek((j-seg["start"])*width)
        b=src.read(width)
    assert len(b)==width
    return b


def exact_blob(c,js,ys,source,packets):
    body=b"EXACT032"+frame(c,js,ys,source,V)+b"".join(packets)
    return body+sha256(body).digest()


def do_seal():
    plan=read(HERE/"draw.json");teacher=read(HERE/"teacher.json");segs=teacher["captured"]
    for s in segs:
        assert file_hash(RAW/"teacher"/s["file"])==s["sha256"]
    header=(DEPOT/"header.bin").read_bytes()
    assert sha256(header).hexdigest()==plan["range_header_sha256"]
    tokens=np.frombuffer(header,dtype="<i4",offset=20).reshape(386,768)
    source=teacher["source_sha256"]
    dst=HERE/"messages";dst.mkdir(exist_ok=True)
    summary={}
    with kernel() as (weights,_,meta):
        for c in plan["blocks"]:
            fname=dst/f"{c}.qcert"; ck=RAW/f"sealed-{c}.json"
            if ck.exists():
                old=read(ck); assert old["sha256"]==file_hash(fname) and old["exact_prefix_sha256"]==file_hash(dst/f"{c}.exact")
                summary[str(c)]=old;continue
            if fname.exists():raise RuntimeError("Preserve completed draw before recovering its interrupted receipt")
            ids=plan["frames"][str(c)]["positions"]; pilot=plan["frames"][str(c)]["pilot"]
            ts={j:int(tokens[c,j+1]) for j in ids}
            body=bytearray(HEADER.pack(MAGIC,0,Q,1)+frame(c,ids,[ts[j] for j in ids],source,V))
            t0=time.perf_counter();cpu=time.process_time()
            upper=None;used=0
            for j in ids:
                raw=native_row(segs,c,j);used+=len(raw)
                _,lp,active=oracle.subset(raw,V)
                if len(active):upper=max(float(lp[active].max()),upper if upper is not None else -16.)
                keep,_,m,b,r=levels(weights(raw,V))
                assert np.array_equal(keep,active)
                coins=np.frombuffer(os.urandom(len(keep)*8),dtype="<u8")>>24
                body.extend(packet(m,keep,b+(coins<r),v=V))
            body.extend(struct.pack("<f",0. if upper is None else upper));body.extend(sha256(body).digest())
            with fname.open("xb") as fp:fp.write(body)
            elapsed=time.perf_counter()-t0;cpus=time.process_time()-cpu
            rec,width,_,_=open_record(fname)
            assert set(rec)=={(c,j) for j in ids} and width==V
            # Use an actual framed prefix, including the checksum. Reading the first rejected row is a paid cost.
            start=time.perf_counter();cpu=time.process_time();packets=[];kept=[];extra=0
            for j in pilot:
                raw=native_row(segs,c,j);extra+=len(raw)
                canonical,_=retained(raw,ts[j],V);new=pack(canonical)
                assert unpack(new,V)==canonical
                if 8+48+8*(len(kept)+1)+sum(map(len,packets))+len(new)+32>len(body):break
                kept.append(j);packets.append(new)
            exact=exact_blob(c,kept,[ts[j] for j in kept],source,packets)
            with (dst/f"{c}.exact").open("xb") as fp:fp.write(exact)
            prefix_elapsed=time.perf_counter()-start;prefix_cpu=time.process_time()-cpu
            info=dict(chunk=c,sha256=file_hash(fname),bytes=len(body),writer_source_bytes=used,writer_seconds=elapsed,
                      writer_cpu=cpus,exact_prefix_sha256=sha256(exact).hexdigest(),exact_bytes=len(exact),
                      exact_positions=kept,exact_examined_source_bytes=extra,exact_build_seconds=prefix_elapsed,
                      exact_build_cpu=prefix_cpu,raw_rows_under_count_bytes=max(0,(len(body)-8-48-32)//(496648+8)),
                      over_512k=len(body)>524288)
            freeze(ck,info);summary[str(c)]=info
    freeze(HERE/"sealed.json",dict(plan_sha256=file_hash(HERE/"draw.json"),teacher_sha256=file_hash(HERE/"teacher.json"),
                                   external_header_bytes=len(header),runtime=meta,blocks=summary))
    print(len(summary),"first messages",sum(a["bytes"] for a in summary.values()),"bytes")


if __name__=="__main__":do_seal()
