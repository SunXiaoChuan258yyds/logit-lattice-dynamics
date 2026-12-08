"""Measure the precommitted service and verify the two complete physical archives."""
from contextlib import contextmanager
import ctypes as ct
import hashlib
import json
import os
import struct
import time
from unittest.mock import patch

from input import CH,DATA,HERE,N,OBJ,ORDER,PREFIX,PREFIXFILE,U,V,W,cpu_guard,event,put,sha
from pilot_eval import archive,bind,target
from stock import get_rows


def pass_from_full(stock,write):
    out=DATA/"effective.nka"
    tmp=out.with_suffix(".tmp")
    digest=hashlib.sha256()
    start=time.perf_counter()
    cpu=time.process_time()
    tally=0
    verify_kernel=None
    if write:
        global_prior=json.loads((HERE.parent/"whole-archive/result.json").read_bytes())
        # Reuse the already hash-verified b13032 sufficient-information checker.
        from input import ROOT
        path=ROOT.parent/"native-holdout-whole"/"ttindall"/"word-check.dll"
        if sha(path)!=global_prior["verification_kernel_sha256"]:raise ValueError("Unexpected semantic checker")
        verify_kernel=ct.CDLL(str(path))
        verify_kernel.check_words.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_float,ct.c_float,ct.c_void_p,ct.c_void_p]
        verify_kernel.check_words.restype=ct.c_int
    made=[]
    fout=tmp.open("wb") if write else None
    def emit(data):
        nonlocal tally
        if fout:fout.write(data)
        digest.update(data)
        tally+=len(data)
    try:
        with stock.open("rb") as f:
            assert f.read(9)==archive.PREFIX+b"L"
            prefix=f.read(PREFIX)
            dims=archive.layout(prefix[:20])
            ch=hashlib.sha256(prefix)
            full=hashlib.sha256(prefix)
            emit(archive.PREFIX+b"E"+prefix)
            for i,packet in get_rows(f,dims):
                if i%32==0:cpu_guard()
                row=archive.decode_packet(packet[4:],V)
                full.update(row)
                j=target(prefix,dims,i)
                can,_=archive.retained(row,j,V)
                ch.update(can)
                b=archive.pack_row(can)
                if write:
                    if archive.decode_packet(b[4:],V)!=can:raise ValueError("Canonical packet mismatch")
                    if row[:8]!=can[:8] or row[8+2*j:10+2*j]!=can[8+2*j:10+2*j]:
                        raise ValueError("Canonical header or target mismatch")
                    import numpy as np
                    rr=np.frombuffer(row,"<u2",offset=8)
                    cc=np.frombuffer(can,"<u2",offset=8)
                    active=(ct.c_int*3)()
                    tops=(ct.c_int*3)()
                    if verify_kernel.check_words(V,rr.ctypes.data,cc.ctypes.data,*struct.unpack_from("<ff",row),active,tops):
                        raise ValueError(f"Active coordinates or top token changed at row {i}")
                emit(b)
                made.append((len(packet),len(b)))
            trailer=f.read(104)
            if len(trailer)!=104 or f.read(1) or full.hexdigest()!=OBJ["sha256"]:
                raise ValueError("Complete source did not match published identity")
            read=f.tell()
        emit(archive.END+full.digest()+ch.digest())
        emit(digest.digest())
        if fout:
            fout.flush()
            os.fsync(fout.fileno())
            fout.close()
            fout=None
            tmp.replace(out)
    finally:
        if fout:fout.close()
    result=dict(mode="write" if write else "count_only",source_bytes=read,bytes_processed=tally,
                bytes_written=tally if write else 0,full_sha256=full.hexdigest(),
                canonical_sha256=ch.hexdigest(),file_sha256=digest.hexdigest(),
                cpu_s=time.process_time()-cpu,wall_s=time.perf_counter()-start)
    if write:
        result.update(sufficiency_rows=dims.rows,semantic_check_sha256=global_prior["verification_kernel_sha256"],
                      semantic_arithmetic=["unfused FP32","true FP32 FMA","double then FP32"])
    return result,made


def restore_check(archive_path,expected):
    h=hashlib.sha256()
    count=0
    clock=time.perf_counter()
    cpu=time.process_time()
    class Sink:
        def write(self,b):
            nonlocal count
            count+=len(b)
            h.update(b)
            return len(b)
    @contextmanager
    def sink(*unused):yield Sink()
    with patch.object(archive,"atomic_output",sink):
        stats=archive.restore(archive_path,DATA/"unused-stream-to-hash")
    if count!=OBJ["size"] or h.hexdigest()!=expected or stats["archive_sha256"]!=sha(archive_path):
        raise ValueError("Physical archive restore failed")
    return dict(**stats,streamed_bytes=count,restore_cpu_s=time.process_time()-cpu,restore_wall_s=time.perf_counter()-clock)


def serve(path,ref,scans):
    """Each sweep really reads the entire reference file at application I/O level."""
    receipts=[]
    for k in range(1,scans+1):
        start=time.perf_counter()
        cpu=time.process_time()
        h=hashlib.sha256()
        total=0
        with path.open("rb",buffering=0) as f:
            while True:
                b=f.read(1<<20)
                if not b:break
                total+=len(b)
                if total%(16<<20)==0:cpu_guard()
                h.update(b)
        assert h.hexdigest()==ref and total==path.stat().st_size
        receipts.append([k,total,time.process_time()-cpu,time.perf_counter()-start])
    return receipts


def run():
    import csv,gzip,io
    bind()
    seal=HERE/"devvexus-indexed-seal.json"
    while not seal.exists():time.sleep(4)
    full=DATA/"lossless.nka"
    eff=DATA/"effective.nka"
    event("canonical_census_started",sealed_index_sha256=sha(seal))
    true,rows=pass_from_full(full,True)
    put(DATA/"conversion-receipt.json",true)
    original=json.loads((DATA/"stock.json").read_bytes())
    count_only,comparison=pass_from_full(full,False)
    put(DATA/"count-receipt.json",count_only)
    if count_only["file_sha256"]!=true["file_sha256"] or rows!=comparison:
        raise ValueError("Count-only waiting control differs from actual conversion")
    af=restore_check(full,OBJ["sha256"])
    put(DATA/"verified-full-restore.json",af)
    ae=restore_check(eff,true["canonical_sha256"])
    put(DATA/"verified-effective-restore.json",ae)
    file=HERE/"row-sizes.csv.gz"
    with file.open("wb") as o,gzip.GzipFile(filename="",mode="wb",fileobj=o,mtime=0) as z:
        with io.TextIOWrapper(z,encoding="ascii",newline="") as t:
            w=csv.writer(t,lineterminator="\n")
            w.writerow(["row","full","effective"])
            w.writerows((i,f,e) for i,(f,e) in enumerate(rows))
    finish(full,eff,rows,file,seal,true,count_only,af,ae,original)


def finish(full,eff,rows,file,seal,true,count_only,af,ae,original):
    result=dict(A=OBJ["size"],F=full.stat().st_size,E=eff.stat().st_size,N=N,full_verify=af,effective_verify=ae,
                index=original["index"],creation_cpu_s=original["writer_cpu_s"],
                conversion=true,count_only=count_only,charged_scans={},row_sizes_sha256=sha(file),
                raw_seal_sha256=sha(HERE/"raw-seal.json"),index_seal_sha256=sha(seal))
    if sum(x for x,_ in rows)+PREFIX+113!=result["F"] or sum(y for _,y in rows)+PREFIX+113!=result["E"]:
        raise ValueError("Packet census does not match disk")
    put(DATA/"validation-in-progress.json",result)
    for label,path,sweep in (("full",full,14),("effective",eff,13)):
        receipt=DATA/(label+"-complete-scans.json")
        ref=af["archive_sha256"] if label=="full" else ae["archive_sha256"]
        if receipt.exists():
            prior=json.loads(receipt.read_bytes())
            if prior["archive_sha256"]!=ref:raise ValueError("Stale scan receipt")
            done=prior["scans"]
            assert len(done)<=sweep and all(x[0]==i+1 and x[1]==path.stat().st_size for i,x in enumerate(done))
        else:done=[]
        while len(done)<sweep:
            r=serve(path,ref,1)[0]
            r[0]=len(done)+1
            done.append(r)
            put(receipt,dict(archive_sha256=ref,scans=done))
            result["charged_scans"][label]=done
            put(DATA/"validation-in-progress.json",result)
        result["charged_scans"][label]=done
    records=[json.loads(s) for s in (DATA/"progress.ndjson").read_bytes().splitlines()]
    network={k:sum(r["received"] for r in records if r["event"]=="http" and r["kind"]==k)
             for k in ("prefix","pilot","remaining")}
    assert sum(network.values())==OBJ["size"]
    ranges=sorted((r["first"],r["first"]+r["received"]) for r in records if r["event"]=="http" and r["received"])
    assert ranges[0][0]==0 and ranges[-1][1]==OBJ["size"] and all(a[1]==b[0] for a,b in zip(ranges,ranges[1:]))
    result["network"]=dict(received=network,zero_overlap_complete_file=True,positive_body_ranges=len(ranges),
                           retries=sum(r["event"]=="transport_retry" for r in records))
    result["retention"]=dict(compressed_bytes=result["F"]+result["E"],source_range_rows=N,
                             pilot_duplicates_released=0)
    if result["F"]+result["E"]>3_000_000_000:
        assert sha(eff)==ae["archive_sha256"]
        eff.unlink()
        result["retention"]["canonical_rebuildable_released"]=result["E"]
    ingress=json.loads((DATA/"pilot-ingress.json").read_bytes())
    for i,digest in ingress["order"]:
        f=DATA/"raw-pilot"/f"row-{i:05d}.bin"
        if not f.exists():continue
        if f.parent.resolve()!=(DATA/"raw-pilot").resolve() or sha(f)!=digest:raise ValueError("Pilot duplicate identity")
        result["retention"]["pilot_duplicates_released"]+=f.stat().st_size
        f.unlink()
    put(HERE/"census.json",result)
    event("census_verified",A=result["A"],F=result["F"],E=result["E"],paid_network=sum(network.values()))


if __name__=="__main__":
    run()
