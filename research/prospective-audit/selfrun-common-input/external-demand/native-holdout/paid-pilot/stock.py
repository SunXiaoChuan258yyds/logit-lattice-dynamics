"""Single acquisition in bounded disjoint ranges, then a verified lossless stock."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time

from input import CH,DATA,HERE,N,OBJ,ORDER,PREFIX,PREFIXFILE,U,V,W,cpu_guard,event,guard,put,retrieve,sample_path,sha
from pilot_eval import archive,bind,make_index

PARTS=DATA/"parts"
PARTS.mkdir(exist_ok=True)
SEG=DATA/"ranges"
SEG.mkdir(exist_ok=True)
OID=OBJ["sha256"]


def paths(c):
    return PARTS/f"{c:03d}.frames", PARTS/f"{c:03d}.json"


def plan(c):
    start=PREFIX+c*CH*W
    finish=start+CH*W
    cursor=start
    result=[]
    for idx in sorted(i for i in ORDER if i//CH==c):
        first=PREFIX+idx*W
        while cursor<first:
            end=min(first,cursor+(16<<20))
            result.append((cursor,end,SEG/f"range-{cursor}-{end}.bin",False))
            cursor=end
        result.append((first,first+W,sample_path(idx),True))
        cursor=first+W
    while cursor<finish:
        end=min(finish,cursor+(16<<20))
        result.append((cursor,end,SEG/f"range-{cursor}-{end}.bin",False))
        cursor=end
    return result


def get_chunk(c):
    layout=plan(c)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(retrieve,s,e-1,p,"remaining") for s,e,p,previous in layout if not previous]
        for job in jobs:job.result()
    return layout


def encode(c,layout):
    frames,receipt=paths(c)
    cpu_guard()
    start=time.perf_counter()
    cpu=time.process_time()
    source=hashlib.sha256()
    raw=bytearray()
    for first,end,path,previous in layout:
        chunk=path.read_bytes()
        if len(chunk)!=end-first:raise ValueError("Incomplete chunk range")
        raw.extend(chunk)
        source.update(chunk)
    assert len(raw)==CH*W
    offsets=[0]
    tmp=frames.with_suffix(".tmp")
    with tmp.open("wb") as f:
        for j in range(CH):
            if j%8==0:cpu_guard()
            row=raw[j*W:(j+1)*W]
            packet=archive.pack_row(row)
            if archive.decode_packet(packet[4:],V)!=row:raise ValueError("Lossless pack mismatch")
            f.write(packet)
            offsets.append(f.tell())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,frames)
    disk=hashlib.sha256()
    with frames.open("rb") as out:
        for i in range(CH):
            packet=out.read(offsets[i+1]-offsets[i])
            if len(packet)!=4+struct.unpack_from("<I",packet)[0]:raise ValueError("Bad physical frame")
            disk.update(archive.decode_packet(packet[4:],V))
        assert not out.read(1)
    if source.digest()!=disk.digest():raise ValueError("Recovered chunk SHA")
    rec=dict(chunk=c,original_sha256=source.hexdigest(),bytes=frames.stat().st_size,
             packet_sha256=sha(frames),offsets=offsets,raw_bytes=len(raw),
             cpu_s=time.process_time()-cpu,wall_s=time.perf_counter()-start)
    put(receipt,rec)
    for _,_,path,previous in layout:
        if not previous:
            assert path.parent.resolve()==SEG.resolve()
            path.unlink()
    event("stock_chunk_verified",chunk=c,bytes=rec["bytes"])
    return rec


def get_rows(f,dims):
    for i in range(dims.rows):
        b=f.read(4)
        z,=struct.unpack("<I",b)
        if not 9<=z<=dims.row_size+1:raise ValueError("Corrupt packet size")
        packet=f.read(z)
        if len(packet)!=z:raise ValueError("Short packet")
        yield i,b+packet


def assemble(recs):
    prefix=PREFIXFILE.read_bytes()
    source=hashlib.sha256(prefix)
    output=hashlib.sha256()
    final=DATA/"lossless.nka"
    tmp=final.with_suffix(".part")
    cpu_guard()
    with tmp.open("wb") as dst:
        def emit(b):
            dst.write(b)
            output.update(b)
        emit(archive.PREFIX+b"L"+prefix)
        for c,rec in enumerate(recs):
            cpu_guard()
            frames,_=paths(c)
            assert sha(frames)==rec["packet_sha256"]
            with frames.open("rb") as f:
                for i in range(CH):
                    packet=f.read(rec["offsets"][i+1]-rec["offsets"][i])
                    emit(packet)
                    source.update(archive.decode_packet(packet[4:],V))
                assert not f.read(1)
        if source.hexdigest()!=OID:raise ValueError("Published original SHA does not match")
        emit(archive.END+source.digest()*2)
        emit(output.digest())
        dst.flush()
        os.fsync(dst.fileno())
    tmp.replace(final)
    assert sha(final)==output.hexdigest()
    index=make_index(final,DATA/"lossless.idx",output.hexdigest())
    receipt=dict(source_sha256=source.hexdigest(),sha256=output.hexdigest(),bytes=final.stat().st_size,
                 rows=N,raw_source_bytes=OBJ["size"],index=index,chunk_digests=[r["original_sha256"] for r in recs],
                 writer_cpu_s=sum(r["cpu_s"] for r in recs),writer_wall_inside_chunks_s=sum(r["wall_s"] for r in recs))
    put(DATA/"stock.json",receipt)
    for c,r in enumerate(recs):
        f,_=paths(c)
        if f.parent.resolve()!=PARTS.resolve() or sha(f)!=r["packet_sha256"]:raise ValueError("Fragment changed")
        f.unlink()
    event("stock_verified",bytes=receipt["bytes"],source_sha256=OID,archive_sha256=output.hexdigest())


def run():
    bind()
    while not (HERE/"raw-seal.json").is_file():time.sleep(3)
    if (DATA/"stock.json").is_file():
        assert sha(DATA/"lossless.nka")==json.loads((DATA/"stock.json").read_bytes())["sha256"]
        return
    recs=[]
    first=0
    while first<N//CH and paths(first)[1].exists():
        f,m=paths(first)
        r=json.loads(m.read_bytes())
        assert sha(f)==r["packet_sha256"]
        recs.append(r)
        first+=1
    with ThreadPoolExecutor(max_workers=1) as producer:
        future=producer.submit(get_chunk,first) if first<N//CH else None
        for c in range(first,N//CH):
            prepared=future.result()
            future=producer.submit(get_chunk,c+1) if c+1<N//CH else None
            recs.append(encode(c,prepared))
    assemble(recs)


if __name__=="__main__":
    run()
